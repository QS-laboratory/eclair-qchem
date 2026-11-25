"""Construction of spin-orbital fermionic Hamiltonians."""

from __future__ import annotations

from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit_nature.second_q.operators import FermionicOp


NumericArray = NDArray[np.number[Any]]

_HERMITIAN_ATOL = 1.0e-10
_HERMITIAN_RTOL = 1.0e-10


def _coefficient_threshold(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("coefficient_threshold must be a non-negative real number.")
    threshold = float(value)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("coefficient_threshold must be finite and non-negative.")
    return threshold


def _one_body_matrix(value: ArrayLike) -> NumericArray:
    matrix = np.asarray(value)
    if not np.issubdtype(matrix.dtype, np.number):
        raise TypeError("one_body_integrals must contain numeric values.")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            "one_body_integrals must be a square matrix; "
            f"got shape={matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("one_body_integrals must contain only finite values.")
    if not np.allclose(
        matrix,
        matrix.conj().T,
        atol=_HERMITIAN_ATOL,
        rtol=_HERMITIAN_RTOL,
    ):
        raise ValueError("one_body_integrals must be Hermitian.")
    return matrix


def _two_body_tensor(value: ArrayLike, *, size: int) -> NumericArray:
    tensor = np.asarray(value)
    if not np.issubdtype(tensor.dtype, np.number):
        raise TypeError("two_body_integrals must contain numeric values.")
    expected_shape = (size,) * 4
    if tensor.shape != expected_shape:
        raise ValueError(
            f"two_body_integrals must have shape {expected_shape}; got {tensor.shape}."
        )
    if not np.all(np.isfinite(tensor)):
        raise ValueError("two_body_integrals must contain only finite values.")
    if not np.allclose(
        tensor,
        tensor.transpose(1, 0, 3, 2),
        atol=_HERMITIAN_ATOL,
        rtol=_HERMITIAN_RTOL,
    ):
        raise ValueError(
            "two_body_integrals must satisfy g[p,q,r,s] = g[q,p,s,r]."
        )
    if not np.allclose(
        tensor,
        tensor.transpose(2, 3, 0, 1).conj(),
        atol=_HERMITIAN_ATOL,
        rtol=_HERMITIAN_RTOL,
    ):
        raise ValueError(
            "two_body_integrals must satisfy "
            "g[p,q,r,s] = conj(g[r,s,p,q])."
        )
    return tensor


def _add_term(terms: dict[str, complex], label: str, coefficient: complex) -> None:
    terms[label] = terms.get(label, 0.0j) + complex(coefficient)


def build_one_body_fermionic_operator(
    one_body_integrals: ArrayLike,
    *,
    coefficient_threshold: float = 1.0e-12,
) -> FermionicOp:
    """Build a spin-independent one-body operator in alpha/beta block order."""

    matrix = _one_body_matrix(one_body_integrals)
    threshold = _coefficient_threshold(coefficient_threshold)
    num_spatial_orbitals = matrix.shape[0]
    terms: dict[str, complex] = {}

    for spin_offset in (0, num_spatial_orbitals):
        for p in range(num_spatial_orbitals):
            for q in range(num_spatial_orbitals):
                coefficient = matrix[p, q]
                if abs(coefficient) > threshold:
                    _add_term(
                        terms,
                        f"+_{p + spin_offset} -_{q + spin_offset}",
                        coefficient,
                    )

    operator = FermionicOp(
        terms,
        num_spin_orbitals=2 * num_spatial_orbitals,
    ).normal_order().simplify(atol=threshold)
    if not operator.is_hermitian(atol=_HERMITIAN_ATOL):
        raise ValueError(
            "The one-body fermionic operator is not Hermitian within tolerance."
        )
    return operator


def build_fermionic_hamiltonian(
    one_body_integrals: ArrayLike,
    two_body_integrals: ArrayLike,
    *,
    coefficient_threshold: float = 1.0e-12,
) -> FermionicOp:
    r"""Build the active-space electronic Hamiltonian.

    Spin-orbital indices are ordered as all alpha orbitals followed by all beta
    orbitals. For physicist-notation integrals, the two-body contribution is

    .. math::

        \frac{1}{2}\sum_{pqrs\sigma\tau} g_{pqrs}
        a^\dagger_{p\sigma}a^\dagger_{q\tau}a_{s\tau}a_{r\sigma}.
    """

    one_body = _one_body_matrix(one_body_integrals)
    threshold = _coefficient_threshold(coefficient_threshold)
    num_spatial_orbitals = one_body.shape[0]
    two_body = _two_body_tensor(
        two_body_integrals,
        size=num_spatial_orbitals,
    )

    terms = dict(
        build_one_body_fermionic_operator(
            one_body,
            coefficient_threshold=threshold,
        ).items()
    )
    for sigma_offset in (0, num_spatial_orbitals):
        for tau_offset in (0, num_spatial_orbitals):
            for p in range(num_spatial_orbitals):
                p_spin = p + sigma_offset
                for q in range(num_spatial_orbitals):
                    q_spin = q + tau_offset
                    for r in range(num_spatial_orbitals):
                        r_spin = r + sigma_offset
                        for s in range(num_spatial_orbitals):
                            coefficient = 0.5 * two_body[p, q, r, s]
                            if abs(coefficient) <= threshold:
                                continue
                            s_spin = s + tau_offset
                            _add_term(
                                terms,
                                f"+_{p_spin} +_{q_spin} -_{s_spin} -_{r_spin}",
                                coefficient,
                            )

    hamiltonian = FermionicOp(
        terms,
        num_spin_orbitals=2 * num_spatial_orbitals,
    ).normal_order().simplify(atol=threshold)
    if not hamiltonian.is_hermitian(atol=_HERMITIAN_ATOL):
        raise ValueError(
            "The fermionic Hamiltonian is not Hermitian within numerical tolerance."
        )
    return hamiltonian
