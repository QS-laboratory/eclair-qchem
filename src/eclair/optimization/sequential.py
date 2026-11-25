"""Five-sample sequential coordinate optimization."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from ..results import OptimizationResult
from .objective import (
    ObjectiveFunction,
    ObjectiveTracker,
    validated_parameter_vector,
)


SequentialCallback = Callable[[int, NDArray[np.float64], float], None]

_SAMPLE_OFFSETS = np.array(
    [0.0, np.pi / 4.0, -np.pi / 4.0, np.pi / 2.0, -np.pi / 2.0]
)


def _positive_integer(value: int, *, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    validated = int(value)
    if validated < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return validated


def _finite_tolerance(
    value: float,
    *,
    name: str,
    strictly_positive: bool,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    validated = float(value)
    invalid_sign = validated <= 0.0 if strictly_positive else validated < 0.0
    if not np.isfinite(validated) or invalid_sign:
        qualifier = "positive" if strictly_positive else "non-negative"
        raise ValueError(f"{name} must be finite and {qualifier}.")
    return validated


def _harmonic_energy(coefficients: NDArray[np.float64], angle: float) -> float:
    return float(
        coefficients[0]
        + coefficients[1] * np.cos(angle)
        + coefficients[2] * np.sin(angle)
        + coefficients[3] * np.cos(2.0 * angle)
        + coefficients[4] * np.sin(2.0 * angle)
    )


class SequentialOptimizer:
    """Optimize each periodic parameter using an exact five-point fit.

    For every coordinate, the objective is represented as

    ``c0 + c1*cos(theta) + c2*sin(theta) + c3*cos(2*theta) + c4*sin(2*theta)``.

    This is the exact coordinate dependence of the supported statevector
    polar and first-order trotter circuits. Sampling/noisy objectives may not
    satisfy this model exactly and require a separate convergence policy.
    """

    __slots__ = (
        "_callback",
        "_coordinate_tolerance",
        "_energy_tolerance",
        "_grid_points",
        "_maxiter",
    )

    def __init__(
        self,
        *,
        maxiter: int = 100,
        energy_tolerance: float = 1.0e-8,
        coordinate_tolerance: float = 1.0e-10,
        grid_points: int = 361,
        callback: SequentialCallback | None = None,
    ) -> None:
        self._maxiter = _positive_integer(maxiter, name="maxiter")
        self._energy_tolerance = _finite_tolerance(
            energy_tolerance,
            name="energy_tolerance",
            strictly_positive=False,
        )
        self._coordinate_tolerance = _finite_tolerance(
            coordinate_tolerance,
            name="coordinate_tolerance",
            strictly_positive=True,
        )
        self._grid_points = _positive_integer(
            grid_points,
            name="grid_points",
            minimum=8,
        )
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None.")
        self._callback = callback

    @property
    def maxiter(self) -> int:
        return self._maxiter

    @property
    def energy_tolerance(self) -> float:
        return self._energy_tolerance

    @property
    def coordinate_tolerance(self) -> float:
        return self._coordinate_tolerance

    @property
    def grid_points(self) -> int:
        return self._grid_points

    def minimize(
        self,
        objective: ObjectiveFunction,
        initial_parameters: NDArray[np.float64],
    ) -> OptimizationResult:
        """Run sequential sweeps until the sweep energy change converges."""

        parameters = validated_parameter_vector(initial_parameters)
        tracked_objective = ObjectiveTracker(objective)
        previous_energy = tracked_objective(parameters)
        history = [previous_energy]

        if parameters.size == 0:
            return OptimizationResult(
                objective_value=previous_energy,
                parameters=parameters,
                success=True,
                message="No parameters to optimize.",
                num_function_evaluations=tracked_objective.num_function_evaluations,
                num_iterations=0,
                history=history,
            )

        for sweep_index in range(1, self._maxiter + 1):
            for coordinate in range(parameters.size):
                coefficients = self._fit_coordinate(
                    tracked_objective,
                    parameters,
                    coordinate,
                )
                parameters[coordinate] = self._minimum_angle(
                    coefficients,
                    current_angle=parameters[coordinate],
                )

            current_energy = tracked_objective(parameters)
            history.append(current_energy)
            if self._callback is not None:
                self._callback(
                    sweep_index,
                    np.array(parameters, copy=True),
                    current_energy,
                )

            if abs(current_energy - previous_energy) <= self._energy_tolerance:
                return OptimizationResult(
                    objective_value=current_energy,
                    parameters=parameters,
                    success=True,
                    message=(
                        "Sequential optimization converged by sweep energy change."
                    ),
                    num_function_evaluations=(
                        tracked_objective.num_function_evaluations
                    ),
                    num_iterations=sweep_index,
                    history=history,
                )
            previous_energy = current_energy

        return OptimizationResult(
            objective_value=history[-1],
            parameters=parameters,
            success=False,
            message="Sequential optimization reached the maximum number of sweeps.",
            num_function_evaluations=tracked_objective.num_function_evaluations,
            num_iterations=self._maxiter,
            history=history,
        )

    @staticmethod
    def _fit_coordinate(
        objective: ObjectiveTracker,
        parameters: NDArray[np.float64],
        coordinate: int,
    ) -> NDArray[np.float64]:
        sample_angles = parameters[coordinate] + _SAMPLE_OFFSETS
        energies: list[float] = []
        for angle in sample_angles:
            candidate = np.array(parameters, copy=True)
            candidate[coordinate] = angle
            energies.append(objective(candidate))

        design_matrix = np.column_stack(
            (
                np.ones(5),
                np.cos(sample_angles),
                np.sin(sample_angles),
                np.cos(2.0 * sample_angles),
                np.sin(2.0 * sample_angles),
            )
        )
        coefficients, _, rank, _ = np.linalg.lstsq(
            design_matrix,
            np.asarray(energies),
            rcond=None,
        )
        if rank != 5 or not np.all(np.isfinite(coefficients)):
            raise ValueError("The five-point harmonic fit is singular or non-finite.")
        return np.asarray(coefficients, dtype=float)

    def _minimum_angle(
        self,
        coefficients: NDArray[np.float64],
        *,
        current_angle: float,
    ) -> float:
        harmonic_scale = float(np.linalg.norm(coefficients[1:]))
        constant_scale = max(1.0, abs(float(coefficients[0])))
        if harmonic_scale <= 100.0 * np.finfo(float).eps * constant_scale:
            return float(current_angle % (2.0 * np.pi))

        angle_grid = np.linspace(
            0.0,
            2.0 * np.pi,
            self._grid_points,
            endpoint=False,
        )
        energies = np.array(
            [_harmonic_energy(coefficients, angle) for angle in angle_grid]
        )
        grid_index = int(np.argmin(energies))
        spacing = 2.0 * np.pi / self._grid_points
        grid_minimum = angle_grid[grid_index]
        result = minimize_scalar(
            lambda angle: _harmonic_energy(coefficients, angle),
            bounds=(grid_minimum - spacing, grid_minimum + spacing),
            method="bounded",
            options={"xatol": self._coordinate_tolerance},
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError("Coordinate minimization did not converge.")
        return float(result.x % (2.0 * np.pi))
