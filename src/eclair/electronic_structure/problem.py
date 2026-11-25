"""Electronic-structure preprocessing facade used by VQE solvers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..results import HamiltonianResult, ObservableResult

from .active_space import ActiveSpaceIntegrals, reduce_active_space
from .fermionic_hamiltonian import build_fermionic_hamiltonian
from .input_data import ElectronicStructureInput
from .jordan_wigner import jordan_wigner_map
from .observables import build_qubit_observables


class ElectronicStructureProblem:
    """Prepare a fixed electronic-structure problem for VQE.

    Frozen-core contraction of the externally supplied MO integrals is
    performed exactly once during construction. The object contains no
    geometry, basis-set, magnetic-field, SCF, orbital-optimization, or AO-to-MO
    transformation logic.
    """

    def __init__(
        self,
        data: ElectronicStructureInput,
        *,
        frozen_core_orbitals: Iterable[int] = (),
        coefficient_threshold: float = 1.0e-12,
    ) -> None:
        if not isinstance(data, ElectronicStructureInput):
            raise TypeError("data must be an ElectronicStructureInput instance.")

        self._data = data
        self._active_space = reduce_active_space(
            data,
            frozen_core_orbitals=frozen_core_orbitals,
        )

        fermionic_hamiltonian = build_fermionic_hamiltonian(
            self._active_space.one_body_integrals,
            self._active_space.two_body_integrals,
            coefficient_threshold=coefficient_threshold,
        )
        self._hamiltonian = HamiltonianResult(
            qubit_hamiltonian=jordan_wigner_map(
                fermionic_hamiltonian,
                coefficient_threshold=coefficient_threshold,
            ),
            energy_offset=self._active_space.energy_offset,
            num_spatial_orbitals=self._active_space.num_spatial_orbitals,
            num_electrons=self._active_space.num_electrons,
            active_orbitals=self._active_space.active_orbitals,
            fermionic_hamiltonian=fermionic_hamiltonian,
        )
        self._observables = build_qubit_observables(
            self._active_space,
            coefficient_threshold=coefficient_threshold,
        )

    @property
    def data(self) -> ElectronicStructureInput:
        """Validated MO-basis input data."""

        return self._data

    @property
    def active_space(self) -> ActiveSpaceIntegrals:
        """Frozen-core contracted active-space integrals and metadata."""

        return self._active_space

    @property
    def hamiltonian(self) -> HamiltonianResult:
        """Cached fermionic and Jordan-Wigner Hamiltonians."""

        return self._hamiltonian

    @property
    def observables(self) -> Mapping[str, ObservableResult]:
        """Cached Jordan-Wigner observables keyed by the input names."""

        return self._observables
