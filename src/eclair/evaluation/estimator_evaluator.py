"""Placeholder for future Estimator and hardware-oriented evaluation."""

from __future__ import annotations

from typing import Any


class EstimatorEvaluator:
    """Reserved entry point for a future Qiskit Estimator implementation.

    This scaffold intentionally provides no backend, transpilation, layout,
    shots, precision, or mitigation behavior yet. Statevector evaluation
    remains the only supported execution path.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # TODO: Implement this after the supported Qiskit Estimator API,
        # backend contract, transpilation policy, and observable-layout policy
        # have been specified and covered by fake-backend integration tests.
        raise NotImplementedError(
            "Estimator evaluation is planned but not implemented yet. "
            "Use StatevectorEvaluator for the current release."
        )
