"""Independent occupation-basis matrices for excitation-circuit tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from eclair.excitations import Excitation


def _apply_ladder_operator(
    basis_index: int,
    spin_orbital: int,
    *,
    creation: bool,
) -> tuple[int, int] | None:
    """Apply one fermionic ladder operator to an occupation basis state."""

    occupied = bool(basis_index & (1 << spin_orbital))
    if creation == occupied:
        return None

    lower_orbitals = basis_index & ((1 << spin_orbital) - 1)
    sign = -1 if lower_orbitals.bit_count() % 2 else 1
    if creation:
        updated_index = basis_index | (1 << spin_orbital)
    else:
        updated_index = basis_index & ~(1 << spin_orbital)
    return updated_index, sign


def excitation_operator_matrix(
    excitation: Excitation,
) -> NDArray[np.complex128]:
    r"""Return the matrix of ``A`` without using ECLAIR's mapper.

    For ``A_ij^ab = a_a^dagger a_b^dagger a_j a_i``, operators are
    applied to a ket from right to left: annihilate ``i`` then ``j``, create
    ``b`` then ``a``.
    """

    num_qubits = 2 * excitation.num_spatial_orbitals
    dimension = 1 << num_qubits
    matrix = np.zeros((dimension, dimension), dtype=np.complex128)
    operations = (
        *((index, False) for index in excitation.occupied),
        *((index, True) for index in reversed(excitation.virtual)),
    )

    for source_index in range(dimension):
        target_index = source_index
        amplitude = 1
        for spin_orbital, creation in operations:
            applied = _apply_ladder_operator(
                target_index,
                spin_orbital,
                creation=creation,
            )
            if applied is None:
                break
            target_index, sign = applied
            amplitude *= sign
        else:
            matrix[target_index, source_index] = amplitude
    return matrix


def exact_excitation_unitary(
    excitation: Excitation,
    amplitude: complex,
) -> NDArray[np.complex128]:
    r"""Return ``exp(amplitude*A - amplitude.conj()*A_dagger)`` exactly."""

    operator = excitation_operator_matrix(excitation)
    unitary = np.eye(operator.shape[0], dtype=np.complex128)
    magnitude = abs(amplitude)
    if magnitude == 0.0:
        return unitary

    cosine = np.cos(magnitude)
    scaled_sine = np.sin(magnitude) / magnitude
    target_indices, source_indices = np.nonzero(operator)
    for target_index, source_index in zip(
        target_indices,
        source_indices,
        strict=True,
    ):
        fermionic_sign = operator[target_index, source_index]
        unitary[source_index, source_index] = cosine
        unitary[target_index, target_index] = cosine
        unitary[target_index, source_index] = (
            fermionic_sign * amplitude * scaled_sine
        )
        unitary[source_index, target_index] = (
            -fermionic_sign.conjugate()
            * amplitude.conjugate()
            * scaled_sine
        )
    return unitary
