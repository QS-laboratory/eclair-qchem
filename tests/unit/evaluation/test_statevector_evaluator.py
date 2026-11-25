"""Tests for deterministic statevector expectation evaluation."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp, Statevector

from eclair.circuits import build_uccsd_ansatz
from eclair.evaluation import StatevectorEvaluation, StatevectorEvaluator


def _ansatz_and_parameters():
    ansatz = build_uccsd_ansatz(2, (1, 1), implementation="polar")
    parameters = np.array([0.17, 0.31, -0.23, 0.28, 0.41, -0.19])
    return ansatz, parameters


def test_statevector_uses_the_ansatz_parameter_layout() -> None:
    ansatz, parameters = _ansatz_and_parameters()
    evaluator = StatevectorEvaluator(ansatz)

    actual = evaluator.statevector(parameters)
    expected = Statevector.from_instruction(ansatz.assign_parameters(parameters))

    assert evaluator.ansatz is ansatz
    assert evaluator.validation_tolerance == 1.0e-10
    np.testing.assert_allclose(actual.data, expected.data, atol=1.0e-12)


def test_evaluate_reuses_one_state_for_named_operators() -> None:
    ansatz, parameters = _ansatz_and_parameters()
    evaluator = StatevectorEvaluator(ansatz)
    operators = {
        "energy": SparsePauliOp.from_list(
            [
                ("IIII", -0.7),
                ("IIIZ", 0.43),
                ("IXXI", -0.18),
                ("YIIY", 0.09),
            ]
        ),
        "dipole_z": SparsePauliOp.from_list(
            [
                ("IIII", 1.2),
                ("IZII", -0.35),
                ("ZIII", 0.27),
            ]
        ),
    }

    evaluation = evaluator.evaluate(parameters, operators)
    expected_state = evaluator.statevector(parameters)

    assert isinstance(evaluation, StatevectorEvaluation)
    np.testing.assert_allclose(evaluation.statevector.data, expected_state.data)
    for name, operator in operators.items():
        dense_expected = np.vdot(
            expected_state.data,
            operator.to_matrix() @ expected_state.data,
        ).real
        assert evaluation.expectation_values[name] == pytest.approx(dense_expected)
    with pytest.raises(TypeError):
        evaluation.expectation_values["new"] = 0.0  # type: ignore[index]


def test_single_expectation_value_matches_batched_evaluation() -> None:
    ansatz, parameters = _ansatz_and_parameters()
    evaluator = StatevectorEvaluator(ansatz)
    operator = SparsePauliOp.from_list(
        [("IIII", 0.5), ("IIIZ", -0.2), ("ZIII", 0.4)]
    )

    single = evaluator.expectation_value(parameters, operator)
    batched = evaluator.evaluate(parameters, {"hamiltonian": operator})

    assert single == pytest.approx(batched.expectation_values["hamiltonian"])


def test_trotter_ansatz_is_supported() -> None:
    ansatz = build_uccsd_ansatz(2, (1, 1), implementation="trotter")
    parameters = np.array([-0.12, 0.21, 0.34, -0.16, 0.18, 0.29])
    evaluator = StatevectorEvaluator(ansatz)
    operator = SparsePauliOp.from_list(
        [("IIII", -0.3), ("IIZZ", 0.7), ("XXII", -0.11)]
    )

    value = evaluator.expectation_value(parameters, operator)
    state = Statevector.from_instruction(ansatz.assign_parameters(parameters))
    expected = np.vdot(state.data, operator.to_matrix() @ state.data).real

    assert value == pytest.approx(expected)


def test_empty_operator_mapping_still_returns_the_bound_state() -> None:
    ansatz, parameters = _ansatz_and_parameters()
    evaluator = StatevectorEvaluator(ansatz)

    evaluation = evaluator.evaluate(parameters, {})

    assert dict(evaluation.expectation_values) == {}
    expected = Statevector.from_instruction(ansatz.assign_parameters(parameters))
    np.testing.assert_allclose(evaluation.statevector.data, expected.data)


def test_evaluator_rejects_invalid_operators() -> None:
    ansatz, parameters = _ansatz_and_parameters()
    evaluator = StatevectorEvaluator(ansatz)

    with pytest.raises(TypeError, match="mapping"):
        evaluator.evaluate(parameters, [])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        evaluator.evaluate(
            parameters,
            {"": SparsePauliOp.from_list([("IIII", 1.0)])},
        )
    with pytest.raises(TypeError, match="SparsePauliOp"):
        evaluator.evaluate(parameters, {"invalid": np.eye(16)})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="has 2 qubits"):
        evaluator.evaluate(
            parameters,
            {"wrong_size": SparsePauliOp.from_list([("ZI", 1.0)])},
        )
    with pytest.raises(ValueError, match="Hermitian"):
        evaluator.evaluate(
            parameters,
            {"non_hermitian": SparsePauliOp.from_list([("IIII", 1.0j)])},
        )


@pytest.mark.parametrize(
    ("tolerance", "error_type"),
    [
        (True, TypeError),
        ("1e-10", TypeError),
        (-1.0, ValueError),
        (np.inf, ValueError),
        (np.nan, ValueError),
    ],
)
def test_evaluator_rejects_invalid_validation_tolerance(
    tolerance: object,
    error_type: type[Exception],
) -> None:
    ansatz, _ = _ansatz_and_parameters()

    with pytest.raises(error_type):
        StatevectorEvaluator(  # type: ignore[arg-type]
            ansatz,
            validation_tolerance=tolerance,
        )


def test_evaluator_delegates_parameter_vector_validation() -> None:
    ansatz, _ = _ansatz_and_parameters()
    evaluator = StatevectorEvaluator(ansatz)

    with pytest.raises(ValueError, match="Expected 6 parameters"):
        evaluator.statevector([0.0, 0.1])
    with pytest.raises(ValueError, match="finite"):
        evaluator.statevector([0.0, 0.1, 0.2, 0.3, 0.4, np.nan])


def test_evaluator_requires_uccsd_ansatz() -> None:
    with pytest.raises(TypeError, match="UCCSDAnsatz"):
        StatevectorEvaluator(object())  # type: ignore[arg-type]
