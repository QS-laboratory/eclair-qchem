"""Shared validation and accounting for numerical objective functions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


ObjectiveFunction = Callable[[NDArray[np.float64]], float]


def validated_parameter_vector(values: ArrayLike) -> NDArray[np.float64]:
    """Return a finite, mutable copy of a real one-dimensional vector."""

    raw = np.asarray(values)
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError("initial_parameters must contain real numeric values.")
    if raw.ndim != 1:
        raise ValueError(
            "initial_parameters must be one-dimensional; "
            f"got shape={raw.shape}."
        )
    parameters = np.array(raw, dtype=float, copy=True)
    if not np.all(np.isfinite(parameters)):
        raise ValueError("initial_parameters must contain only finite values.")
    return parameters


class ObjectiveTracker:
    """Validate objective outputs and retain one value per function call."""

    __slots__ = ("_objective", "_values")

    def __init__(self, objective: ObjectiveFunction) -> None:
        if not callable(objective):
            raise TypeError("objective must be callable.")
        self._objective = objective
        self._values: list[float] = []

    @property
    def num_function_evaluations(self) -> int:
        """Number of successful objective evaluations."""

        return len(self._values)

    @property
    def values(self) -> tuple[float, ...]:
        """Objective values in evaluation order."""

        return tuple(self._values)

    def __call__(self, parameters: ArrayLike) -> float:
        candidate = validated_parameter_vector(parameters)
        raw_value = np.asarray(self._objective(candidate))
        if (
            raw_value.ndim != 0
            or not np.issubdtype(raw_value.dtype, np.number)
            or np.iscomplexobj(raw_value)
            or np.issubdtype(raw_value.dtype, np.bool_)
        ):
            raise TypeError("objective must return one real scalar value.")
        value = float(raw_value)
        if not np.isfinite(value):
            raise ValueError("objective must return a finite value.")
        self._values.append(value)
        return value
