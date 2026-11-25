"""SciPy BFGS adapter with ECLAIR result normalization."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import OptimizeResult, minimize

from ..results import OptimizationResult
from .objective import (
    ObjectiveFunction,
    ObjectiveTracker,
    validated_parameter_vector,
)


GradientFunction = Callable[[NDArray[np.float64]], ArrayLike]
BFGSCallback = Callable[[int, NDArray[np.float64], float], None]


class BFGSOptimizer:
    """Unconstrained BFGS optimization of a real parameter vector.

    Polar radial parameters are intentionally unconstrained. Negative working
    magnitudes are canonicalized only after optimization by ``ParameterLayout``.

    If SciPy fails, a finite final gradient norm at most ten times an explicitly
    supplied ``options["gtol"]`` is accepted, using ``options["norm"]`` (infinity
    norm by default). SciPy still optimizes with the original ``gtol``. Without
    an explicit ``gtol``, its success flag is preserved. The result message
    records acceptance and the original SciPy termination reason.

    ``callback(iteration, parameters, energy)`` runs at iterations 20, 40, ...
    and once at termination if the last completed iteration was not reported.
    It receives a mutable parameter copy and the already evaluated energy,
    without adding objective evaluations. Supply it directly or as
    ``options["callback"]`` (also via solver optimizer options). Raising
    ``StopIteration`` stops optimization at a reporting point and returns
    ``success=False``, including when raised by the final notification.
    """

    __slots__ = ("_options", "_callback")

    def __init__(
        self,
        *,
        options: Mapping[str, Any] | None = None,
        callback: BFGSCallback | None = None,
    ) -> None:
        if options is None:
            validated_options: dict[str, Any] = {}
        elif not isinstance(options, Mapping):
            raise TypeError("options must be a mapping or None.")
        else:
            validated_options = dict(options)
            if not all(isinstance(name, str) for name in validated_options):
                raise TypeError("Every BFGS option name must be a string.")
        option_callback = validated_options.pop("callback", None)
        if callback is not None and option_callback is not None:
            raise ValueError("Specify callback either directly or in options, not both.")
        if callback is None:
            callback = option_callback
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None.")
        self._callback = callback
        self._options = MappingProxyType(validated_options)

    @property
    def options(self) -> Mapping[str, Any]:
        """Read-only SciPy BFGS options, excluding the ECLAIR callback."""

        return self._options

    def minimize(
        self,
        objective: ObjectiveFunction,
        initial_parameters: NDArray,
        *,
        jac: GradientFunction | None = None,
    ) -> OptimizationResult:
        """Minimize with an optional real gradient in input parameter order.

        Omitting ``jac`` retains SciPy's numerical differentiation. Gradients
        and callbacks do not add entries to the objective evaluation history.
        No callback is invoked when no BFGS iteration is performed.
        """

        parameters = validated_parameter_vector(initial_parameters)
        tracked_objective = ObjectiveTracker(objective)
        if jac is not None and not callable(jac):
            raise TypeError("jac must be callable or None.")

        def validated_jac(values: NDArray) -> NDArray[np.float64]:
            assert jac is not None
            candidate = validated_parameter_vector(values)
            raw = np.asarray(jac(candidate))
            if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
                raise TypeError("jac must return a vector of real numeric values.")
            if raw.shape != parameters.shape:
                raise ValueError(
                    f"jac must return shape {parameters.shape}; got {raw.shape}."
                )
            gradient = np.array(raw, dtype=float, copy=True)
            if not np.all(np.isfinite(gradient)):
                raise ValueError("jac must return only finite values.")
            return gradient

        iteration = 0
        last_reported_iteration = 0

        def notify(iteration_number: int, result: OptimizeResult) -> None:
            nonlocal last_reported_iteration
            assert self._callback is not None
            last_reported_iteration = iteration_number
            self._callback(
                iteration_number,
                np.array(result.x, dtype=float, copy=True),
                float(result.fun),
            )

        def report_iteration(intermediate_result: OptimizeResult) -> None:
            # This parameter name requests SciPy's evaluated (x, fun) result.
            nonlocal iteration
            iteration += 1
            if iteration % 20 == 0:
                notify(iteration, intermediate_result)

        if parameters.size == 0:
            objective_value = tracked_objective(parameters)
            return OptimizationResult(
                objective_value=objective_value,
                parameters=parameters,
                success=True,
                message="No parameters to optimize.",
                num_function_evaluations=1,
                num_iterations=0,
                history=tracked_objective.values,
            )

        scipy_result = minimize(
            tracked_objective,
            parameters,
            method="BFGS",
            jac=validated_jac if jac is not None else None,
            callback=report_iteration if self._callback is not None else None,
            options=dict(self._options),
        )
        num_iterations = int(getattr(scipy_result, "nit", 0))
        if self._callback is not None and num_iterations > last_reported_iteration:
            try:
                notify(num_iterations, scipy_result)
            except StopIteration:
                # Match SciPy's callback termination contract for the final
                # notification, which runs outside scipy.optimize.minimize.
                scipy_result.success = False
                scipy_result.status = 99
                scipy_result.message = "`callback` raised `StopIteration`."
        success = bool(scipy_result.success)
        message = str(scipy_result.message)
        gtol = self._options.get("gtol")
        if (
            not success
            and gtol is not None
            and np.isfinite(gtol)
            and gtol >= 0
            and scipy_result.status != 99
        ):
            gradient = np.asarray(scipy_result.jac)
            if (
                np.isfinite(scipy_result.fun)
                and np.all(np.isfinite(scipy_result.x))
                and np.all(np.isfinite(gradient))
            ):
                gradient_norm = float(np.linalg.norm(
                    gradient, ord=self._options.get("norm", np.inf)
                ))
                acceptance_tolerance = 10.0 * float(gtol)
                if (
                    np.isfinite(gradient_norm)
                    and np.isfinite(acceptance_tolerance)
                    and gradient_norm <= acceptance_tolerance
                ):
                    success = True
                    message = (
                        f"Accepted by gradient tolerance: {gradient_norm:.6e} "
                        f"<= 10 * gtol ({acceptance_tolerance:.6e}). "
                        f"SciPy termination: {message}"
                    )
        return OptimizationResult(
            objective_value=float(scipy_result.fun),
            parameters=scipy_result.x,
            success=success,
            message=message,
            num_function_evaluations=(
                tracked_objective.num_function_evaluations
            ),
            num_iterations=num_iterations,
            history=tracked_objective.values,
        )
