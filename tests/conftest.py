"""Shared deterministic artificial systems and optional backend fixtures."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pytest
from numpy.typing import NDArray

from eclair import ComplexUCCSDVQE, ElectronicStructureInput, ElectronicStructureProblem
from eclair.evaluation import StatevectorEvaluator


@pytest.fixture(params=["qiskit", "ffsim"])
def solver_type(request):
    """Skip only ffsim cases when the optional dependency is unavailable."""
    if request.param == "ffsim":
        pytest.importorskip("ffsim")
        from eclair.ffsim import FfsimComplexUCCSDVQE

        return FfsimComplexUCCSDVQE
    return ComplexUCCSDVQE


@pytest.fixture(params=["qiskit", "ffsim"])
def evaluator_type(request):
    if request.param == "ffsim":
        pytest.importorskip("ffsim")
        from eclair.ffsim import FfsimEvaluator

        return FfsimEvaluator
    return StatevectorEvaluator


@pytest.fixture(scope="session")
def interacting_problem() -> ElectronicStructureProblem:
    """Two orbitals with complex, nonzero two-electron integrals; no VQE."""
    random = np.random.default_rng(617)
    raw = 0.08 * (
        random.normal(size=(2, 2, 2, 2))
        + 1j * random.normal(size=(2, 2, 2, 2))
    )
    exchanged = 0.5 * (raw + raw.transpose(1, 0, 3, 2))
    two_body = 0.5 * (exchanged + exchanged.transpose(2, 3, 0, 1).conj())
    data = ElectronicStructureInput(
        one_body_integrals=np.array([[-0.73, 0.19 + 0.11j], [0.19 - 0.11j, 0.42]]),
        two_body_integrals=two_body,
        num_electrons=(1, 1),
        nuclear_repulsion_energy=0.37,
        observables={
            "complex_observable": np.array([[0.3, -0.17 + 0.23j], [-0.17 - 0.23j, 0.8]]),
            "number": np.eye(2),
        },
    )
    return ElectronicStructureProblem(data)


@dataclass(frozen=True, slots=True)
class ComplexFrozenCoreCase:
    """Complex MO input with an independently solvable active problem."""

    problem: ElectronicStructureProblem
    mo_one_body: NDArray[np.complex128]
    mo_observables: Mapping[str, NDArray[np.complex128]]
    expected_energy: float
    expected_observables: Mapping[str, float]


@pytest.fixture(scope="session")
def complex_frozen_core_case() -> ComplexFrozenCoreCase:
    """Return a complex noninteracting system with frozen MO index one."""

    mo_one_body = np.array(
        [
            [-0.7, 0.0, 0.18 + 0.14j],
            [0.0, -1.8, 0.0],
            [0.18 - 0.14j, 0.0, 0.3],
        ],
        dtype=np.complex128,
    )
    mo_observables = {
        "complex_observable": np.array(
            [
                [0.2, 0.0, -0.1 + 0.2j],
                [0.0, 2.3, 0.0],
                [-0.1 - 0.2j, 0.0, 1.1],
            ],
            dtype=np.complex128,
        ),
        "weighted_number": np.diag([1.0, 3.0, 2.0]).astype(np.complex128),
    }
    nuclear_repulsion_energy = 0.6
    data = ElectronicStructureInput(
        one_body_integrals=mo_one_body,
        two_body_integrals=np.zeros((3, 3, 3, 3), dtype=np.complex128),
        num_electrons=(2, 2),
        nuclear_repulsion_energy=nuclear_repulsion_energy,
        observables=mo_observables,
    )
    problem = ElectronicStructureProblem(data, frozen_core_orbitals=[1])

    active_indices = (0, 2)
    active_selector = np.ix_(active_indices, active_indices)
    eigenvalues, eigenvectors = np.linalg.eigh(mo_one_body[active_selector])
    occupied_active_orbital = eigenvectors[:, 0]
    energy_offset = nuclear_repulsion_energy + 2.0 * mo_one_body[1, 1].real
    expected_energy = float(energy_offset + 2.0 * eigenvalues[0])
    expected_observables = {
        name: float(
            2.0 * operator[1, 1].real
            + 2.0
            * (
                occupied_active_orbital.conj()
                @ operator[active_selector]
                @ occupied_active_orbital
            ).real
        )
        for name, operator in mo_observables.items()
    }
    return ComplexFrozenCoreCase(
        problem=problem,
        mo_one_body=mo_one_body,
        mo_observables=MappingProxyType(mo_observables),
        expected_energy=expected_energy,
        expected_observables=MappingProxyType(expected_observables),
    )
