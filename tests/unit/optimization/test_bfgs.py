"""Tests for the SciPy BFGS adapter."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from eclair.optimization import BFGSOptimizer


@pytest.mark.parametrize("analytic_gradient", [False, True])
def test_bfgs_minimizes_quadratic_and_normalizes_result(analytic_gradient) -> None:
    target = np.array([0.7, -1.2, 0.35])

    def objective(parameters: np.ndarray) -> float:
        return float(np.sum((parameters - target) ** 2) + 0.4)

    optimizer = BFGSOptimizer(options={"gtol": 1.0e-8, "maxiter": 100})
    gradient_calls = []

    def gradient(parameters):
        gradient_calls.append(True)
        return 2.0 * (parameters - target)

    result = optimizer.minimize(
        objective, np.array([2.0, 0.5, -1.0]),
        jac=gradient if analytic_gradient else None,
    )

    assert result.success
    assert result.objective_value == pytest.approx(0.4, abs=1.0e-12)
    np.testing.assert_allclose(result.parameters, target, atol=1.0e-7)
    assert result.num_function_evaluations == len(result.history)
    assert result.num_function_evaluations > 0
    assert result.num_iterations is not None
    assert not result.parameters.flags.writeable
    assert bool(gradient_calls) == analytic_gradient


def test_bfgs_allows_negative_polar_working_magnitude() -> None:
    target = np.array([0.3, -0.8])
    result = BFGSOptimizer(options={"gtol": 1.0e-9}).minimize(
        lambda parameters: float(np.sum((parameters - target) ** 2)),
        np.array([0.0, -0.1]),
    )

    assert result.success
    assert result.parameters[1] < 0.0
    np.testing.assert_allclose(result.parameters, target, atol=1.0e-7)


def test_bfgs_options_are_copied_and_read_only() -> None:
    options = {"maxiter": 7}
    optimizer = BFGSOptimizer(options=options)
    options["maxiter"] = 99

    assert dict(optimizer.options) == {"maxiter": 7}
    with pytest.raises(TypeError):
        optimizer.options["gtol"] = 1.0e-8  # type: ignore[index]


def test_bfgs_handles_empty_parameter_vector() -> None:
    result = BFGSOptimizer().minimize(
        lambda parameters: 2.75,
        np.array([]),
    )

    assert result.success
    assert result.objective_value == 2.75
    assert result.parameters.size == 0
    assert result.num_function_evaluations == 1
    assert result.num_iterations == 0
    assert result.history == (2.75,)


def test_bfgs_preserves_scipy_nonconvergence_status() -> None:
    result = BFGSOptimizer(options={"maxiter": 0}).minimize(
        lambda parameters: float(np.sum((parameters - 2.0) ** 2)),
        np.array([0.0, 0.0]),
    )

    assert not result.success
    assert result.num_iterations == 0
    assert result.num_function_evaluations == len(result.history)


def test_bfgs_validates_options_parameters_and_objective() -> None:
    with pytest.raises(TypeError, match="mapping"):
        BFGSOptimizer(options=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="option name"):
        BFGSOptimizer(options={1: 2})  # type: ignore[dict-item]

    optimizer = BFGSOptimizer()
    with pytest.raises(TypeError, match="real numeric"):
        optimizer.minimize(lambda parameters: 0.0, np.array([1.0j]))
    with pytest.raises(TypeError, match="callable"):
        optimizer.minimize(None, np.array([0.0]))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real scalar"):
        optimizer.minimize(lambda parameters: [1.0, 2.0], np.array([0.0]))
    with pytest.raises(ValueError, match="finite value"):
        optimizer.minimize(lambda parameters: np.nan, np.array([0.0]))


def _stub_scipy_termination(monkeypatch, gradient, *, success=False, status=2):
    """Control termination data to test ECLAIR's policy, not SciPy convergence."""
    received = {}

    def terminate(objective, initial, *, method, jac, callback, options):
        assert method == "BFGS"
        received.update(options)
        return OptimizeResult(
            x=np.array(initial, copy=True), fun=objective(initial),
            jac=np.asarray(gradient, dtype=float), success=success, status=status,
            message="Controlled SciPy termination.", nit=0,
        )

    monkeypatch.setattr("eclair.optimization.bfgs.minimize", terminate)
    return received


@pytest.mark.parametrize(
    ("final_component", "accepted"),
    [
        pytest.param(np.nextafter(1.25, 0.0), True, id="below-boundary"),
        pytest.param(1.25, True, id="at-boundary"),
        pytest.param(np.nextafter(1.25, np.inf), False, id="above-boundary"),
    ],
)
def test_failed_bfgs_accepts_at_most_ten_times_explicit_gtol(
    monkeypatch, final_component, accepted
):
    # Binary-exact values isolate the inclusive boundary from decimal rounding.
    received = _stub_scipy_termination(monkeypatch, [final_component, 0.0])
    result = BFGSOptimizer(options={"gtol": 0.125}).minimize(
        lambda parameters: float(np.dot(parameters, parameters)), np.zeros(2)
    )

    assert result.success == accepted
    assert received["gtol"] == 0.125  # SciPy must NOT receive the relaxed tolerance.
    assert ("Accepted by gradient tolerance" in result.message) == accepted
    assert "Controlled SciPy termination." in result.message


@pytest.mark.parametrize(
    ("options", "gradient", "accepted"),
    [
        pytest.param({"gtol": 0.125}, [1.0, 1.0], True, id="default-infinity-norm"),
        pytest.param({"gtol": 0.125, "norm": 2}, [1.0, 1.0], False, id="euclidean-above"),
        pytest.param({"gtol": 0.125, "norm": 2}, [0.75, 1.0], True, id="euclidean-boundary"),
    ],
)
def test_relaxed_bfgs_acceptance_uses_the_requested_norm(
    monkeypatch, options, gradient, accepted
):
    _stub_scipy_termination(monkeypatch, gradient)
    result = BFGSOptimizer(options=options).minimize(lambda parameters: 0.0, np.zeros(2))
    assert result.success == accepted


@pytest.mark.parametrize(
    ("options", "gradient", "status"),
    [
        pytest.param({}, [0.0, 0.0], 2, id="no-explicit-gtol"),
        pytest.param({"gtol": 0.125}, [0.0, 0.0], 99, id="callback-stopped"),
        pytest.param({"gtol": 0.125}, [np.nan, 0.0], 2, id="nan-gradient"),
        pytest.param({"gtol": 0.125}, [np.inf, 0.0], 2, id="infinite-gradient"),
        pytest.param({"gtol": 0.0}, [1e-12, 0.0], 2, id="zero-gtol-nonzero-gradient"),
    ],
)
def test_bfgs_does_not_override_ineligible_failures(monkeypatch, options, gradient, status):
    _stub_scipy_termination(monkeypatch, gradient, status=status)
    result = BFGSOptimizer(options=options).minimize(lambda parameters: 0.0, np.zeros(2))
    assert not result.success
    assert result.message == "Controlled SciPy termination."


def test_bfgs_preserves_scipy_success(monkeypatch):
    _stub_scipy_termination(monkeypatch, [2.0, 0.0], success=True, status=0)
    result = BFGSOptimizer(options={"gtol": 0.125}).minimize(
        lambda parameters: 0.0, np.zeros(2)
    )
    assert result.success
    assert result.message == "Controlled SciPy termination."
