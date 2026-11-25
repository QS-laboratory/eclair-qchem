"""Connected active-space observable evaluation tests."""

from __future__ import annotations

import numpy as np

from eclair.circuits import build_uccsd_ansatz
from eclair.evaluation import StatevectorEvaluator

from tests.reference import fermionic_matrix as _one_body_fock_matrix


def test_named_observables_share_state_and_keep_separate_core_offsets(
    complex_frozen_core_case,
) -> None:
    case = complex_frozen_core_case
    problem = case.problem
    ansatz = build_uccsd_ansatz(
        problem.hamiltonian.num_spatial_orbitals,
        problem.hamiltonian.num_electrons,
        implementation="polar",
        excitation_ordering="pair_partitioned",
    )
    parameters = np.array([0.21, -0.32, -0.17, 0.28, 0.39, -0.14])
    evaluator = StatevectorEvaluator(ansatz)
    evaluation = evaluator.evaluate(
        parameters,
        {
            name: observable.qubit_operator
            for name, observable in problem.observables.items()
        },
    )
    state = evaluation.statevector.data
    active_selector = np.ix_((0, 2), (0, 2))

    for name, observable in problem.observables.items():
        active_matrix = _one_body_fock_matrix(
            case.mo_observables[name][active_selector]
        )
        expected_active_value = float(
            np.vdot(state, active_matrix @ state).real
        )
        np.testing.assert_allclose(
            evaluation.expectation_values[name],
            expected_active_value,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            evaluation.expectation_values[name] + observable.core_offset,
            expected_active_value + 2.0 * case.mo_observables[name][1, 1].real,
            atol=1.0e-12,
        )
