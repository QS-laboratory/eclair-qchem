"""Small occupation-basis references, independent of ECLAIR and both backends.

Fermionic signs are computed from occupied lower-index orbitals. Hamiltonians
use H = sum(h[p,q] a_p^dagger a_q)
      + 1/2 sum(g[p,q,r,s] a_p^dagger a_q^dagger a_s a_r), with spin sums.
Excitation rotations use scipy.linalg.expm, not ECLAIR's rotation formulas.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.linalg import expm


def ladder_product_matrix(
    norb: int, operations: Sequence[tuple[int, bool]]
) -> np.ndarray:
    """Apply (orbital, create) operations in right-to-left ket order."""
    dimension = 1 << (2 * norb)
    matrix = np.zeros((dimension, dimension), dtype=complex)
    for source in range(dimension):
        target, sign = source, 1
        for orbital, create in operations:
            if bool(target & (1 << orbital)) == create:
                break
            if (target & ((1 << orbital) - 1)).bit_count() % 2:
                sign = -sign
            target ^= 1 << orbital
        else:
            matrix[target, source] = sign
    return matrix


def fermionic_matrix(
    one_body: np.ndarray, two_body: np.ndarray | None = None
) -> np.ndarray:
    """Build the full Fock-space matrix without a Jordan-Wigner mapper."""
    norb = one_body.shape[0]
    matrix = np.zeros((1 << (2 * norb),) * 2, dtype=complex)
    for spin in (0, norb):
        for p, q in np.ndindex(one_body.shape):
            matrix += one_body[p, q] * ladder_product_matrix(
                norb, ((q + spin, False), (p + spin, True))
            )
    if two_body is not None:
        for sigma in (0, norb):
            for tau in (0, norb):
                for p, q, r, s in np.ndindex(two_body.shape):
                    matrix += 0.5 * two_body[p, q, r, s] * ladder_product_matrix(
                        norb,
                        (
                            (r + sigma, False), (s + tau, False),
                            (q + tau, True), (p + sigma, True),
                        ),
                    )
    return matrix


def ordered_state_function(
    norb: int,
    nelec: tuple[int, int],
    excitations: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    implementation: str,
    *,
    coordinates: str = "public",
) -> Callable[[np.ndarray], np.ndarray]:
    """Prepare a dense reference from explicit excitation labels and order.

    Only labels are supplied by the tests; no circuit, evaluator, derivative,
    parameter conversion, or reference-state builder from ECLAIR is used.
    Cartesian coordinates are alternating (imaginary, real) pairs.
    """
    assert implementation in {"polar", "trotter"}
    assert coordinates in {"public", "cartesian"}
    occupied = (*range(nelec[0]), *range(norb, norb + nelec[1]))
    initial = np.zeros(1 << (2 * norb), dtype=complex)
    initial[sum(1 << p for p in occupied)] = 1.0
    operators = [
        ladder_product_matrix(
            norb,
            tuple((p, False) for p in holes)
            + tuple((p, True) for p in reversed(particles)),
        )
        for holes, particles in excitations
    ]

    def statevector(parameters: np.ndarray) -> np.ndarray:
        values = np.asarray(parameters, dtype=float)
        assert values.shape == (2 * len(operators),)
        state = initial.copy()
        for (first, second), operator in zip(values.reshape(-1, 2), operators):
            adjoint = operator.conj().T
            if implementation == "polar":
                amplitude = (
                    second + 1j * first if coordinates == "cartesian"
                    else second * np.exp(1j * first)
                )
                state = expm(amplitude * operator - amplitude.conjugate() * adjoint) @ state
            else:
                state = expm(1j * first * (operator + adjoint)) @ state
                state = expm(second * (operator - adjoint)) @ state
        return state

    return statevector


def central_difference(
    objective: Callable[[np.ndarray], float],
    parameters: np.ndarray,
    *,
    step: float = 1e-6,
) -> np.ndarray:
    """Differentiate without canonicalizing or changing other coordinates."""
    values = np.asarray(parameters, dtype=float)
    gradient = np.empty_like(values)
    for index in range(values.size):
        plus, minus = values.copy(), values.copy()
        plus[index] += step
        minus[index] -= step
        gradient[index] = (objective(plus) - objective(minus)) / (2 * step)
    return gradient
