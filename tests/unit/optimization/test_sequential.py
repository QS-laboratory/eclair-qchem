"""Tests for five-sample sequential coordinate optimization."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from eclair.circuits import build_uccsd_ansatz
from eclair.evaluation import StatevectorEvaluator
from eclair.optimization import SequentialOptimizer


def _circular_difference(first: float, second: float) -> float:
    return float((first - second + np.pi) % (2.0 * np.pi) - np.pi)


def test_sequential_optimizer_finds_global_coordinate_minimum() -> None:
    target = 1.17

    def objective(parameters: np.ndarray) -> float:
        difference = parameters[0] - target
        return float(-np.cos(difference) + 0.2 * np.cos(2.0 * difference))

    callbacks: list[tuple[int, np.ndarray, float]] = []

    def callback(sweep: int, parameters: np.ndarray, energy: float) -> None:
        callbacks.append((sweep, np.array(parameters, copy=True), energy))
        parameters[:] = 999.0

    optimizer = SequentialOptimizer(
        maxiter=5,
        energy_tolerance=1.0e-12,
        coordinate_tolerance=1.0e-12,
        callback=callback,
    )
    result = optimizer.minimize(objective, np.array([4.8]))

    assert result.success
    assert result.num_iterations == 2
    assert result.num_function_evaluations == 13
    assert len(result.history) == 3
    assert len(callbacks) == 2
    assert abs(_circular_difference(result.parameters[0], target)) < 1.0e-7
    assert result.objective_value == pytest.approx(-0.8, abs=1.0e-12)
    assert not result.parameters.flags.writeable


def test_sequential_optimizer_handles_multiple_coordinates() -> None:
    target = np.array([0.4, 2.1, 5.7])

    def objective(parameters: np.ndarray) -> float:
        return float(np.sum(1.0 - np.cos(parameters - target)))

    result = SequentialOptimizer(
        maxiter=5,
        energy_tolerance=1.0e-12,
    ).minimize(objective, np.array([-0.7, 0.2, 3.0]))

    assert result.success
    assert result.objective_value == pytest.approx(0.0, abs=1.0e-12)
    differences = np.array(
        [
            _circular_difference(actual, expected)
            for actual, expected in zip(result.parameters, target, strict=True)
        ]
    )
    np.testing.assert_allclose(differences, 0.0, atol=1.0e-7)


def test_sequential_optimizer_reports_maximum_sweeps() -> None:
    result = SequentialOptimizer(maxiter=1).minimize(
        lambda parameters: float(np.cos(parameters[0])),
        np.array([0.0]),
    )

    assert not result.success
    assert result.num_iterations == 1
    assert "maximum" in result.message
    assert result.objective_value == pytest.approx(-1.0, abs=1.0e-12)


def test_sequential_optimizer_handles_constant_and_empty_objectives() -> None:
    constant = SequentialOptimizer().minimize(
        lambda parameters: 3.25,
        np.array([-0.2, 9.0]),
    )

    assert constant.success
    assert constant.num_iterations == 1
    np.testing.assert_allclose(
        constant.parameters,
        np.array([-0.2, 9.0]) % (2.0 * np.pi),
    )

    empty = SequentialOptimizer().minimize(
        lambda parameters: 1.5,
        np.array([]),
    )
    assert empty.success
    assert empty.num_iterations == 0
    assert empty.num_function_evaluations == 1
    assert empty.history == (1.5,)
    assert "No parameters" in empty.message


@pytest.mark.parametrize("implementation", ["polar", "trotter"])
def test_supported_ansatz_has_exact_second_order_coordinate_harmonics(
    implementation: str,
) -> None:
    ansatz = build_uccsd_ansatz(
        2,
        (1, 1),
        implementation=implementation,  # type: ignore[arg-type]
    )
    evaluator = StatevectorEvaluator(ansatz)
    operator = SparsePauliOp.from_list(
        [
            ("IIII", -0.4),
            ("IIIZ", 0.31),
            ("IIZI", -0.27),
            ("IZII", 0.22),
            ("ZIII", -0.18),
            ("IXXI", 0.13),
            ("YIIY", -0.09),
            ("XXYY", 0.07),
        ]
    )
    base = np.array([0.17, 0.31, -0.23, 0.28, 0.41, -0.19])
    sample_offsets = np.array(
        [0.0, np.pi / 4.0, -np.pi / 4.0, np.pi / 2.0, -np.pi / 2.0]
    )

    for coordinate in range(ansatz.num_parameters):
        sample_angles = base[coordinate] + sample_offsets
        sampled_energies = []
        for angle in sample_angles:
            parameters = np.array(base, copy=True)
            parameters[coordinate] = angle
            sampled_energies.append(
                evaluator.expectation_value(parameters, operator)
            )
        design = np.column_stack(
            (
                np.ones(5),
                np.cos(sample_angles),
                np.sin(sample_angles),
                np.cos(2.0 * sample_angles),
                np.sin(2.0 * sample_angles),
            )
        )
        coefficients = np.linalg.solve(design, sampled_energies)

        for angle in np.linspace(-np.pi, np.pi, 9):
            parameters = np.array(base, copy=True)
            parameters[coordinate] = angle
            actual = evaluator.expectation_value(parameters, operator)
            expected = float(
                coefficients[0]
                + coefficients[1] * np.cos(angle)
                + coefficients[2] * np.sin(angle)
                + coefficients[3] * np.cos(2.0 * angle)
                + coefficients[4] * np.sin(2.0 * angle)
            )
            assert actual == pytest.approx(expected, abs=1.0e-11)


@pytest.mark.parametrize(
    ("keyword", "value", "error_type"),
    [
        ("maxiter", True, TypeError),
        ("maxiter", 0, ValueError),
        ("energy_tolerance", -1.0, ValueError),
        ("coordinate_tolerance", 0.0, ValueError),
        ("grid_points", 7, ValueError),
        ("callback", "not-callable", TypeError),
    ],
)
def test_sequential_optimizer_rejects_invalid_options(
    keyword: str,
    value: object,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        SequentialOptimizer(**{keyword: value})  # type: ignore[arg-type]


def test_sequential_optimizer_validates_parameters_and_objective() -> None:
    optimizer = SequentialOptimizer()

    with pytest.raises(TypeError, match="real numeric"):
        optimizer.minimize(lambda parameters: 0.0, np.array([1.0j]))
    with pytest.raises(ValueError, match="one-dimensional"):
        optimizer.minimize(lambda parameters: 0.0, np.array([[0.0]]))
    with pytest.raises(ValueError, match="finite"):
        optimizer.minimize(lambda parameters: 0.0, np.array([np.nan]))
    with pytest.raises(TypeError, match="callable"):
        optimizer.minimize(None, np.array([0.0]))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real scalar"):
        optimizer.minimize(lambda parameters: 1.0j, np.array([0.0]))
    with pytest.raises(ValueError, match="finite value"):
        optimizer.minimize(lambda parameters: np.inf, np.array([0.0]))
