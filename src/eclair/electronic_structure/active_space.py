"""Frozen-core contraction and active-space selection."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .input_data import ElectronicStructureInput


NumericArray = NDArray[np.number[Any]]

_REAL_ATOL = 1.0e-10
_REAL_RTOL = 1.0e-10


def _readonly_copy(value: ArrayLike) -> NumericArray:
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _real_scalar(value: complex, *, name: str) -> float:
    scalar = complex(value)
    tolerance = _REAL_ATOL + _REAL_RTOL * abs(scalar.real)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    if abs(scalar.imag) > tolerance:
        raise ValueError(
            f"{name} must be real within numerical tolerance; "
            f"got imaginary part {scalar.imag}."
        )
    return float(scalar.real)


def _validate_frozen_core_orbitals(
    values: Iterable[int],
    *,
    num_spatial_orbitals: int,
    num_electrons: tuple[int, int],
) -> tuple[int, ...]:
    try:
        orbitals = tuple(values)
    except TypeError as error:
        raise TypeError(
            "frozen_core_orbitals must be an iterable of MO indices."
        ) from error

    validated: list[int] = []
    for orbital in orbitals:
        if isinstance(orbital, (bool, np.bool_)) or not isinstance(
            orbital, (int, np.integer)
        ):
            raise TypeError(
                "Every frozen-core orbital index must be an integer; "
                f"got {type(orbital).__name__}."
            )
        orbital = int(orbital)
        if not 0 <= orbital < num_spatial_orbitals:
            raise ValueError(
                "Every frozen-core orbital index must be in the MO range "
                f"[0, {num_spatial_orbitals}); got {orbital}."
            )
        validated.append(orbital)

    if len(set(validated)) != len(validated):
        raise ValueError("frozen_core_orbitals must not contain duplicate indices.")

    first_unoccupied = min(num_electrons)
    invalid = sorted(index for index in validated if index >= first_unoccupied)
    if invalid:
        raise ValueError(
            "Every frozen-core orbital must be doubly occupied in the reference "
            f"configuration; invalid indices: {invalid}."
        )

    return tuple(sorted(validated))


@dataclass(frozen=True, slots=True, eq=False)
class ActiveSpaceObservable:
    """An active-space one-body observable and its frozen-core offset."""

    one_body_integrals: NumericArray
    core_offset: float


@dataclass(frozen=True, slots=True, eq=False)
class ActiveSpaceIntegrals:
    """Hamiltonian integrals and metadata after frozen-core contraction."""

    one_body_integrals: NumericArray
    two_body_integrals: NumericArray
    num_electrons: tuple[int, int]
    frozen_core_orbitals: tuple[int, ...]
    active_orbitals: tuple[int, ...]
    mo_to_active_index: Mapping[int, int]
    nuclear_repulsion_energy: float
    frozen_core_energy: float
    energy_offset: float
    observables: Mapping[str, ActiveSpaceObservable]

    @property
    def num_spatial_orbitals(self) -> int:
        """Number of spatial orbitals in the active space."""

        return len(self.active_orbitals)

    def original_mo_index(self, active_index: int) -> int:
        """Return the original MO column index for one active-space index."""

        return self.active_orbitals[active_index]


def reduce_active_space(
    data: ElectronicStructureInput,
    *,
    frozen_core_orbitals: Iterable[int] = (),
) -> ActiveSpaceIntegrals:
    """Contract doubly occupied core MOs and retain all remaining MOs.

    The occupied orbitals of each spin block are assumed to be the first
    ``n_alpha`` and ``n_beta`` MO columns. Consequently, every frozen-core
    index must be occupied by both spins. Frozen virtual orbitals are not
    supported.
    """

    if not isinstance(data, ElectronicStructureInput):
        raise TypeError("data must be an ElectronicStructureInput instance.")

    num_spatial_orbitals = data.num_spatial_orbitals
    electrons = data.num_electrons
    frozen = _validate_frozen_core_orbitals(
        frozen_core_orbitals,
        num_spatial_orbitals=num_spatial_orbitals,
        num_electrons=electrons,
    )
    nuclear_energy = data.nuclear_repulsion_energy

    frozen_set = frozenset(frozen)
    active = tuple(
        index for index in range(num_spatial_orbitals) if index not in frozen_set
    )
    active_index = np.asarray(active, dtype=int)

    effective_one_body = np.array(
        data.one_body_integrals,
        dtype=np.result_type(
            data.one_body_integrals.dtype,
            data.two_body_integrals.dtype,
        ),
        copy=True,
    )
    for core_index in frozen:
        effective_one_body += (
            2.0 * data.two_body_integrals[:, core_index, :, core_index]
            - data.two_body_integrals[:, core_index, core_index, :]
        )

    active_one_body = _readonly_copy(
        effective_one_body[np.ix_(active_index, active_index)]
    )
    active_two_body = _readonly_copy(
        data.two_body_integrals[
            np.ix_(active_index, active_index, active_index, active_index)
        ]
    )

    frozen_core_energy = 0.0j
    for i in frozen:
        frozen_core_energy += 2.0 * data.one_body_integrals[i, i]
        for j in frozen:
            frozen_core_energy += (
                2.0 * data.two_body_integrals[i, j, i, j]
                - data.two_body_integrals[i, j, j, i]
            )
    core_energy = _real_scalar(frozen_core_energy, name="frozen_core_energy")

    active_observables: dict[str, ActiveSpaceObservable] = {}
    for name, observable in data.observables.items():
        observable_core = 2.0 * sum(observable[i, i] for i in frozen)
        active_observables[name] = ActiveSpaceObservable(
            one_body_integrals=_readonly_copy(
                observable[np.ix_(active_index, active_index)]
            ),
            core_offset=_real_scalar(
                observable_core,
                name=f"observable {name!r} core offset",
            ),
        )

    num_frozen = len(frozen)
    return ActiveSpaceIntegrals(
        one_body_integrals=active_one_body,
        two_body_integrals=active_two_body,
        num_electrons=(electrons[0] - num_frozen, electrons[1] - num_frozen),
        frozen_core_orbitals=frozen,
        active_orbitals=active,
        mo_to_active_index=MappingProxyType(
            {mo_index: index for index, mo_index in enumerate(active)}
        ),
        nuclear_repulsion_energy=nuclear_energy,
        frozen_core_energy=core_energy,
        energy_offset=nuclear_energy + core_energy,
        observables=MappingProxyType(active_observables),
    )
