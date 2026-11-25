"""Tests for the high-level complex UCCSD/VQE workflow."""

from __future__ import annotations

import numpy as np
import pytest

from eclair import (
    ComplexUCCSDVQE,
    ElectronicStructureInput,
    ElectronicStructureProblem,
    VQEResult,
)


def _two_active_orbital_problem() -> ElectronicStructureProblem:
    one_body = np.array(
        [
            [-2.0, 0.0, 0.0],
            [0.0, -1.0, -0.25],
            [0.0, -0.25, 0.4],
        ]
    )
    data = ElectronicStructureInput(
        one_body_integrals=one_body,
        two_body_integrals=np.zeros((3, 3, 3, 3)),
        num_electrons=(2, 2),
        nuclear_repulsion_energy=0.7,
        observables={
            "weighted_occupation": np.diag([3.0, 1.0, 2.0]),
            "__eclair_qubit_energy__": np.eye(3),
        },
    )
    return ElectronicStructureProblem(data, frozen_core_orbitals=[0])


def _exact_noninteracting_values() -> tuple[float, float]:
    active_one_body = np.array([[-1.0, -0.25], [-0.25, 0.4]])
    eigenvalues, eigenvectors = np.linalg.eigh(active_one_body)
    energy_offset = 0.7 + 2.0 * -2.0
    energy = energy_offset + 2.0 * eigenvalues[0]
    lowest_orbital = eigenvectors[:, 0]
    active_observable = np.diag([1.0, 2.0])
    weighted_occupation = 6.0 + 2.0 * float(
        lowest_orbital.conj() @ active_observable @ lowest_orbital
    )
    return energy, weighted_occupation


def test_sequential_solver_runs_complete_polar_workflow() -> None:
    problem = _two_active_orbital_problem()
    solver = ComplexUCCSDVQE(
        problem,
        implementation="polar",
        ordering="spin_blocks",
        optimizer="sequential",
        optimizer_options={
            "maxiter": 8,
            "energy_tolerance": 1.0e-11,
        },
    )

    result = solver.run()
    exact_energy, exact_observable = _exact_noninteracting_values()

    assert isinstance(result, VQEResult)
    assert solver.problem is problem
    assert solver.ansatz.parameter_layout.metadata == result.parameter_metadata
    assert solver.implementation == "polar"
    assert solver.ordering == "spin_blocks"
    assert solver.optimizer == "sequential"
    assert result.success
    assert result.energy == pytest.approx(exact_energy, abs=1.0e-9)
    assert result.energy == pytest.approx(
        result.qubit_energy + result.energy_offset,
        abs=1.0e-12,
    )
    assert result.energy_offset == pytest.approx(-3.3)
    assert result.observables["weighted_occupation"] == pytest.approx(
        exact_observable,
        abs=1.0e-8,
    )
    assert result.observables["__eclair_qubit_energy__"] == pytest.approx(4.0)
    assert result.implementation == "polar"
    assert result.excitation_ordering == "spin_blocks"
    assert result.optimizer == "sequential"
    assert result.frozen_core_orbitals == (0,)
    assert len(result.parameter_metadata) == result.parameters.size
    assert tuple(item.semantic for item in result.parameter_metadata[::2]) == (
        "phase",
        "phase",
        "phase",
    )
    assert np.all(result.parameters[1::2] >= 0.0)
    assert np.all(result.parameters[0::2] >= 0.0)
    assert np.all(result.parameters[0::2] < 2.0 * np.pi)
    assert len(result.optimization_history) == result.num_iterations + 1
    assert not result.parameters.flags.writeable
    with pytest.raises(TypeError):
        result.observables["new"] = 0.0  # type: ignore[index]


def test_bfgs_solver_runs_trotter_pair_partitioned_workflow() -> None:
    problem = _two_active_orbital_problem()
    solver = ComplexUCCSDVQE(
        problem,
        implementation="trotter",
        ordering="pair_partitioned",
        optimizer="bfgs",
        optimizer_options={"gtol": 1.0e-6, "maxiter": 200},
    )

    result = solver.run()
    exact_energy, exact_observable = _exact_noninteracting_values()

    assert result.success
    assert result.energy == pytest.approx(exact_energy, abs=1.0e-9)
    assert result.observables["weighted_occupation"] == pytest.approx(
        exact_observable,
        abs=1.0e-6,
    )
    assert result.implementation == "trotter"
    assert result.excitation_ordering == "pair_partitioned"
    assert result.optimizer == "bfgs"
    assert tuple(item.semantic for item in result.parameter_metadata[::2]) == (
        "imaginary_part",
        "imaginary_part",
        "imaginary_part",
    )
    assert result.num_function_evaluations == len(result.optimization_history)


def test_solver_canonicalizes_negative_polar_magnitude_after_bfgs() -> None:
    data = ElectronicStructureInput(
        one_body_integrals=np.eye(2),
        two_body_integrals=np.zeros((2, 2, 2, 2)),
        num_electrons=(1, 0),
        nuclear_repulsion_energy=0.0,
    )
    solver = ComplexUCCSDVQE(
        ElectronicStructureProblem(data),
        implementation="polar",
        optimizer="bfgs",
        optimizer_options={"gtol": 1.0e-6},
    )

    result = solver.run(initial_parameters=[0.2, -0.4])

    assert result.parameters[0] == pytest.approx(
        (0.2 + np.pi) % (2.0 * np.pi),
        abs=1.0e-6,
    )
    assert result.parameters[1] == pytest.approx(0.4, abs=1.0e-6)
    assert result.energy == pytest.approx(1.0, abs=1.0e-12)


def test_solver_handles_problem_without_excitations() -> None:
    data = ElectronicStructureInput(
        one_body_integrals=np.array([[-1.0]]),
        two_body_integrals=np.zeros((1, 1, 1, 1)),
        num_electrons=(1, 1),
        nuclear_repulsion_energy=0.5,
        observables={"number_weight": np.array([[2.0]])},
    )
    result = ComplexUCCSDVQE(ElectronicStructureProblem(data)).run()

    assert result.success
    assert result.parameters.size == 0
    assert result.parameter_metadata == ()
    assert result.energy == pytest.approx(-1.5)
    assert result.qubit_energy == pytest.approx(-2.0)
    assert result.energy_offset == pytest.approx(0.5)
    assert result.observables == {"number_weight": pytest.approx(4.0)}
    assert result.num_function_evaluations == 1
    assert result.num_iterations == 0


def test_solver_copies_optimizer_options() -> None:
    problem = _two_active_orbital_problem()
    options = {"maxiter": 3}
    solver = ComplexUCCSDVQE(
        problem,
        optimizer="sequential",
        optimizer_options=options,
    )
    options["maxiter"] = 99

    assert dict(solver.optimizer_options) == {"maxiter": 3}
    with pytest.raises(TypeError):
        solver.optimizer_options["maxiter"] = 4  # type: ignore[index]


def test_solver_rejects_invalid_configuration_and_initial_parameters() -> None:
    problem = _two_active_orbital_problem()

    with pytest.raises(TypeError, match="ElectronicStructureProblem"):
        ComplexUCCSDVQE(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        ComplexUCCSDVQE(problem, optimizer="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported implementation"):
        ComplexUCCSDVQE(problem, implementation="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported excitation ordering"):
        ComplexUCCSDVQE(problem, ordering="unknown")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        ComplexUCCSDVQE(problem, optimizer_options=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="option name"):
        ComplexUCCSDVQE(problem, optimizer_options={1: 2})  # type: ignore[dict-item]

    solver = ComplexUCCSDVQE(problem)
    with pytest.raises(ValueError, match="Expected 6 parameters"):
        solver.run([0.0, 0.1])
    with pytest.raises(TypeError, match="real numeric"):
        solver.run(np.zeros(6, dtype=complex))

    invalid_options = ComplexUCCSDVQE(
        problem,
        optimizer="sequential",
        optimizer_options={"unknown_option": 1},
    )
    with pytest.raises(TypeError, match="unexpected keyword"):
        invalid_options.run()
