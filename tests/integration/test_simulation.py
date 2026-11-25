"""Compare both simulators with an independent interacting-system reference."""

import numpy as np
import pytest

from eclair.circuits import build_uccsd_ansatz
from eclair.evaluation import StatevectorEvaluator
from tests.reference import fermionic_matrix, ordered_state_function


@pytest.mark.parametrize("implementation", ["polar", "trotter"])
@pytest.mark.parametrize("ordering", ["spin_blocks", "pair_partitioned"])
@pytest.mark.parametrize("zero_amplitudes", [False, True], ids=["complex", "zero"])
def test_simulators_match_independent_state_energy_and_observables(
    interacting_problem, implementation, ordering, zero_amplitudes
):
    pytest.importorskip("ffsim")
    from eclair.ffsim import FfsimEvaluator

    problem = interacting_problem
    data = problem.data
    ansatz = build_uccsd_ansatz(
        2, (1, 1), implementation=implementation, excitation_ordering=ordering
    )
    values = np.array([0.27, 0.19, -0.41, -0.23, 0.52, 0.17])
    if zero_amplitudes:
        values[1::2] = 0.0
        if implementation == "trotter":
            values[::2] = 0.0

    reference_state = ordered_state_function(
        2, (1, 1), [(e.occupied, e.virtual) for e in ansatz.excitations], implementation
    )(values)
    reference_matrices = {
        "energy": fermionic_matrix(data.one_body_integrals, data.two_body_integrals),
        **{name: fermionic_matrix(matrix) for name, matrix in data.observables.items()},
    }
    operators = {
        "energy": problem.hamiltonian.qubit_hamiltonian,
        **{name: observable.qubit_operator for name, observable in problem.observables.items()},
    }
    qiskit_result = StatevectorEvaluator(ansatz).evaluate(values, operators)
    ffsim_evaluator = FfsimEvaluator(ansatz)
    ffsim_result = ffsim_evaluator.evaluate(values, operators)

    # Embed the sector state in the same occupation basis; allow a global phase.
    indices = np.asarray(ffsim_evaluator.ansatz.basis_indices, dtype=int)
    assert set(indices) == {0b0101, 0b1001, 0b0110, 0b1010}
    assert len(indices) == 4
    ffsim_state = np.zeros(16, dtype=complex)
    ffsim_state[indices] = ffsim_result.statevector.vec
    for state in (qiskit_result.statevector.data, ffsim_state):
        assert np.vdot(state, state).real == pytest.approx(1.0, abs=2e-12, rel=0)
        overlap = np.vdot(reference_state, state)
        assert abs(overlap) == pytest.approx(1.0, abs=2e-12, rel=0)
        np.testing.assert_allclose(state, overlap * reference_state, atol=2e-12, rtol=0)

    for name, matrix in reference_matrices.items():
        expected = np.vdot(reference_state, matrix @ reference_state)
        assert abs(expected.imag) < 1e-12
        qiskit_value = qiskit_result.expectation_values[name]
        ffsim_value = ffsim_result.expectation_values[name]
        assert qiskit_value == pytest.approx(expected.real, abs=2e-11, rel=0)
        assert ffsim_value == pytest.approx(expected.real, abs=2e-11, rel=0)
        assert ffsim_value == pytest.approx(qiskit_value, abs=2e-11, rel=0)

    assert ffsim_result.expectation_values["number"] == pytest.approx(2.0, abs=1e-12, rel=0)
