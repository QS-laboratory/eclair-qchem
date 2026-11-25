"""End-to-end VQE tests using deterministic complex artificial data."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from eclair.circuits import (
    build_polar_excitation_circuit,
    build_reference_state,
    build_uccsd_ansatz,
)


@pytest.mark.parametrize(
    ("implementation", "ordering", "optimizer", "optimizer_options"),
    [
        (
            "polar",
            "spin_blocks",
            "sequential",
            {"maxiter": 10, "energy_tolerance": 1.0e-10},
        ),
        (
            "polar",
            "pair_partitioned",
            "bfgs",
            {"gtol": 1.0e-6, "maxiter": 200},
        ),
        (
            "trotter",
            "pair_partitioned",
            "bfgs",
            {"gtol": 1.0e-6, "maxiter": 200},
        ),
    ],
)
def test_complex_mo_input_reaches_independent_active_space_solution(
    complex_frozen_core_case,
    solver_type,
    implementation: str,
    ordering: str,
    optimizer: str,
    optimizer_options: dict[str, float | int],
) -> None:
    case = complex_frozen_core_case
    problem = case.problem
    solver = solver_type(
        problem,
        implementation=implementation,  # type: ignore[arg-type]
        ordering=ordering,  # type: ignore[arg-type]
        optimizer=optimizer,  # type: ignore[arg-type]
        optimizer_options=optimizer_options,
    )

    result = solver.run()

    np.testing.assert_allclose(
        problem.data.one_body_integrals,
        case.mo_one_body,
        atol=1.0e-12,
    )
    assert np.any(np.abs(problem.data.one_body_integrals.imag) > 0.0)
    assert problem.active_space.frozen_core_orbitals == (1,)
    assert problem.active_space.active_orbitals == (0, 2)
    assert problem.active_space.num_electrons == (1, 1)
    assert problem.hamiltonian.energy_offset == pytest.approx(-3.0)
    assert result.success
    assert result.energy == pytest.approx(case.expected_energy, abs=1.0e-9)
    assert result.energy == pytest.approx(
        result.qubit_energy + result.energy_offset,
        abs=1.0e-12,
    )
    for name, expected in case.expected_observables.items():
        assert result.observables[name] == pytest.approx(expected, abs=5.0e-6)
    assert result.implementation == implementation
    assert result.excitation_ordering == ordering
    assert result.optimizer == optimizer
    assert len(result.parameter_metadata) == result.parameters.size
    assert result.frozen_core_orbitals == (1,)
    if implementation == "polar":
        assert np.all(result.parameters[1::2] >= 0.0)
        assert np.all((0.0 <= result.parameters[::2]) & (result.parameters[::2] < 2 * np.pi))
        assert {item.semantic for item in result.parameter_metadata} == {"phase", "magnitude"}


def test_more_than_ten_excitations_bind_in_layout_not_lexical_order() -> None:
    ansatz = build_uccsd_ansatz(
        4,
        (1, 1),
        implementation="polar",
        excitation_ordering="pair_partitioned",
    )
    values = np.linspace(-0.31, 0.37, ansatz.num_parameters)
    bound_ansatz = ansatz.assign_parameters(values)

    manual = build_reference_state(4, (1, 1)).circuit
    for excitation_index, excitation in enumerate(ansatz.excitations):
        phase, magnitude = values[
            2 * excitation_index : 2 * excitation_index + 2
        ]
        manual.compose(
            build_polar_excitation_circuit(
                excitation,
                phase=phase,
                magnitude=magnitude,
            ),
            qubits=range(manual.num_qubits),
            inplace=True,
        )

    assert len(ansatz.excitations) == 15
    assert ansatz.num_parameters == 30
    assert ansatz.parameter_layout.parameter_names[20:22] == (
        "ucc_0010_phase",
        "ucc_0010_magnitude",
    )
    np.testing.assert_allclose(
        Statevector.from_instruction(bound_ansatz).data,
        Statevector.from_instruction(manual).data,
        atol=1.0e-12,
    )
