"""Validated input data supplied by an external quantum-chemistry code."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


NumericArray = NDArray[np.number[Any]]

_HERMITIAN_ATOL = 1.0e-10
_HERMITIAN_RTOL = 1.0e-10
_REAL_SCALAR_ATOL = 1.0e-12


def _readonly_numeric_array(value: ArrayLike, *, name: str) -> NumericArray:
    """Return an owned, finite, read-only numeric array."""

    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values; got dtype={array.dtype}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    owned = np.array(array, copy=True)
    owned.setflags(write=False)
    return owned


def _validate_square_matrix(
    array: NumericArray,
    *,
    name: str,
    size: int,
    require_hermitian: bool,
) -> None:
    expected_shape = (size, size)
    if array.shape != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}; got {array.shape}."
        )
    if require_hermitian and not np.allclose(
        array,
        array.conj().T,
        atol=_HERMITIAN_ATOL,
        rtol=_HERMITIAN_RTOL,
    ):
        raise ValueError(f"{name} must be Hermitian within numerical tolerance.")


def _validate_physicist_two_body_symmetry(array: NumericArray) -> None:
    """Validate the symmetries of complex physicist-notation integrals.

    With ``g[p, q, r, s] = <p q | r s>``, exchanging the two electrons gives
    ``g[p, q, r, s] = g[q, p, s, r]`` and Hermitian conjugation gives
    ``g[p, q, r, s] = conj(g[r, s, p, q])``.
    """

    if not np.allclose(
        array,
        array.transpose(1, 0, 3, 2),
        atol=_HERMITIAN_ATOL,
        rtol=_HERMITIAN_RTOL,
    ):
        raise ValueError(
            "two_body_integrals must satisfy the physicist-notation "
            "electron-exchange symmetry g[p,q,r,s] = g[q,p,s,r]."
        )
    if not np.allclose(
        array,
        array.transpose(2, 3, 0, 1).conj(),
        atol=_HERMITIAN_ATOL,
        rtol=_HERMITIAN_RTOL,
    ):
        raise ValueError(
            "two_body_integrals must satisfy the physicist-notation "
            "Hermitian symmetry g[p,q,r,s] = conj(g[r,s,p,q])."
        )


def _validate_num_electrons(
    value: tuple[int, int],
    *,
    num_spatial_orbitals: int,
) -> tuple[int, int]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("num_electrons must be a tuple (n_alpha, n_beta).")

    validated: list[int] = []
    for name, count in zip(("n_alpha", "n_beta"), value, strict=True):
        if isinstance(count, (bool, np.bool_)) or not isinstance(
            count, (int, np.integer)
        ):
            raise TypeError(f"{name} must be an integer; got {type(count).__name__}.")
        count = int(count)
        if count < 0:
            raise ValueError(f"{name} must be non-negative; got {count}.")
        if count > num_spatial_orbitals:
            raise ValueError(
                f"{name}={count} exceeds the number of supplied molecular "
                f"orbitals ({num_spatial_orbitals})."
            )
        validated.append(count)

    return validated[0], validated[1]


def _validate_real_scalar(value: Any, *, name: str) -> float:
    array = np.asarray(value)
    if array.ndim != 0 or not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must be a real scalar.")

    scalar = complex(array.item())
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    if abs(scalar.imag) > _REAL_SCALAR_ATOL:
        raise ValueError(f"{name} must be real; got imaginary part {scalar.imag}.")
    return float(scalar.real)


@dataclass(frozen=True, slots=True)
class ElectronicStructureInput:
    """Electronic-structure data consumed by ECLAIR.

    The one- and two-electron integrals and every observable must already be in
    the same orthonormal spatial-MO basis. Two-electron integrals must use
    physicist notation. Establishing the orthonormality, ordering, phase
    convention, and cross-array consistency of that MO basis is the
    responsibility of the external quantum-chemistry program that generated
    the data.

    The supplied orbital space is interpreted before ECLAIR performs any
    frozen-core contraction. MO indices used by downstream APIs refer directly
    to the axes of the supplied integral arrays.
    """

    one_body_integrals: ArrayLike
    two_body_integrals: ArrayLike
    num_electrons: tuple[int, int]
    nuclear_repulsion_energy: float
    observables: Mapping[str, ArrayLike] = field(default_factory=dict)

    def __post_init__(self) -> None:
        one_body_integrals = _readonly_numeric_array(
            self.one_body_integrals,
            name="one_body_integrals",
        )
        if (
            one_body_integrals.ndim != 2
            or one_body_integrals.shape[0] != one_body_integrals.shape[1]
        ):
            raise ValueError(
                "one_body_integrals must be a square MO-basis matrix; "
                f"got shape={one_body_integrals.shape}."
            )
        num_spatial_orbitals = one_body_integrals.shape[0]
        if num_spatial_orbitals == 0:
            raise ValueError("one_body_integrals must contain at least one MO.")
        _validate_square_matrix(
            one_body_integrals,
            name="one_body_integrals",
            size=num_spatial_orbitals,
            require_hermitian=True,
        )

        two_body_integrals = _readonly_numeric_array(
            self.two_body_integrals,
            name="two_body_integrals",
        )
        expected_two_body_shape = (num_spatial_orbitals,) * 4
        if two_body_integrals.shape != expected_two_body_shape:
            raise ValueError(
                "two_body_integrals must have shape "
                f"{expected_two_body_shape}; got {two_body_integrals.shape}."
            )
        _validate_physicist_two_body_symmetry(two_body_integrals)

        num_electrons = _validate_num_electrons(
            self.num_electrons,
            num_spatial_orbitals=num_spatial_orbitals,
        )
        nuclear_repulsion_energy = _validate_real_scalar(
            self.nuclear_repulsion_energy,
            name="nuclear_repulsion_energy",
        )

        if not isinstance(self.observables, Mapping):
            raise TypeError("observables must be a mapping from names to MO matrices.")

        observables: dict[str, NumericArray] = {}
        for observable_name, observable_value in self.observables.items():
            if not isinstance(observable_name, str) or not observable_name:
                raise ValueError("Every observable name must be a non-empty string.")
            observable = _readonly_numeric_array(
                observable_value,
                name=f"observables[{observable_name!r}]",
            )
            _validate_square_matrix(
                observable,
                name=f"observables[{observable_name!r}]",
                size=num_spatial_orbitals,
                require_hermitian=True,
            )
            observables[observable_name] = observable

        object.__setattr__(self, "one_body_integrals", one_body_integrals)
        object.__setattr__(self, "two_body_integrals", two_body_integrals)
        object.__setattr__(self, "num_electrons", num_electrons)
        object.__setattr__(
            self,
            "nuclear_repulsion_energy",
            nuclear_repulsion_energy,
        )
        object.__setattr__(self, "observables", MappingProxyType(observables))

    @property
    def num_spatial_orbitals(self) -> int:
        """Number of supplied molecular orbitals."""

        return int(self.one_body_integrals.shape[0])
