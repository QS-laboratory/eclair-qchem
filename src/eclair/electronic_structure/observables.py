"""Construction of active-space qubit observables."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from ..results import ObservableResult

from .active_space import ActiveSpaceIntegrals
from .fermionic_hamiltonian import build_one_body_fermionic_operator
from .jordan_wigner import jordan_wigner_map


def build_qubit_observables(
    active_space: ActiveSpaceIntegrals,
    *,
    coefficient_threshold: float = 1.0e-12,
) -> Mapping[str, ObservableResult]:
    """Build every named one-body observable using the Hamiltonian layout."""

    if not isinstance(active_space, ActiveSpaceIntegrals):
        raise TypeError("active_space must be an ActiveSpaceIntegrals instance.")

    results: dict[str, ObservableResult] = {}
    for name, observable in active_space.observables.items():
        fermionic_operator = build_one_body_fermionic_operator(
            observable.one_body_integrals,
            coefficient_threshold=coefficient_threshold,
        )
        results[name] = ObservableResult(
            name=name,
            qubit_operator=jordan_wigner_map(
                fermionic_operator,
                coefficient_threshold=coefficient_threshold,
            ),
            core_offset=observable.core_offset,
        )
    return MappingProxyType(results)
