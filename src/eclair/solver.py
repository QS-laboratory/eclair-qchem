"""High-level complex UCCSD/VQE workflow."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from .circuits import UCCSDAnsatz, build_uccsd_ansatz
from .electronic_structure import ElectronicStructureProblem
from .evaluation import (
    ParticleNumberSectorStatevectorEvaluator,
    StatevectorEvaluator,
)
from .excitations import ExcitationOrdering
from .optimization import BFGSOptimizer, SequentialOptimizer
from .parameter_layout import ParameterImplementation
from .results import OptimizationResult, VQEResult


OptimizerName = Literal["sequential", "bfgs"]
SUPPORTED_OPTIMIZERS: tuple[OptimizerName, ...] = ("sequential", "bfgs")
EvaluationName = Literal["statevector", "particle_number_sector"]
SUPPORTED_EVALUATIONS: tuple[EvaluationName, ...] = (
    "statevector",
    "particle_number_sector",
)


class ComplexUCCSDVQE:
    """Solve a prepared electronic-structure problem with complex UCCSD.

    ``evaluation="statevector"`` keeps the full-space expectation path.
    ``evaluation="particle_number_sector"`` caches operator blocks for the
    active alpha/beta electron counts; full statevectors are still generated.
    BFGS uses analytic statevector gradients in the existing parameter layout.
    Both optimizers accept ``optimizer_options["callback"]`` with signature
    ``callback(iteration, parameters, energy)``; iterations count BFGS steps or
    sequential sweeps, starting at one.
    """

    __slots__ = (
        "_ansatz",
        "_evaluation",
        "_evaluator",
        "_implementation",
        "_optimizer",
        "_optimizer_options",
        "_ordering",
        "_problem",
    )

    def __init__(
        self,
        problem: ElectronicStructureProblem,
        *,
        implementation: ParameterImplementation = "polar",
        ordering: ExcitationOrdering = "spin_blocks",
        optimizer: OptimizerName = "sequential",
        optimizer_options: Mapping[str, Any] | None = None,
        evaluation: EvaluationName = "statevector",
    ) -> None:
        if not isinstance(problem, ElectronicStructureProblem):
            raise TypeError(
                "problem must be an ElectronicStructureProblem instance."
            )
        if optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"Unsupported optimizer {optimizer!r}; expected one of "
                f"{SUPPORTED_OPTIMIZERS}."
            )
        if evaluation not in SUPPORTED_EVALUATIONS:
            raise ValueError(
                f"Unsupported evaluation {evaluation!r}; expected one of "
                f"{SUPPORTED_EVALUATIONS}."
            )
        if optimizer_options is None:
            options: dict[str, Any] = {}
        elif not isinstance(optimizer_options, Mapping):
            raise TypeError("optimizer_options must be a mapping or None.")
        else:
            options = dict(optimizer_options)
            if not all(isinstance(name, str) for name in options):
                raise TypeError("Every optimizer option name must be a string.")

        hamiltonian = problem.hamiltonian
        ansatz = build_uccsd_ansatz(
            hamiltonian.num_spatial_orbitals,
            hamiltonian.num_electrons,
            implementation=implementation,
            excitation_ordering=ordering,
        )
        self._problem = problem
        self._implementation = implementation
        self._ordering = ordering
        self._optimizer = optimizer
        self._optimizer_options = MappingProxyType(options)
        self._ansatz = ansatz
        self._evaluation = evaluation
        self._evaluator: StatevectorEvaluator
        if evaluation == "particle_number_sector":
            sector_evaluator = ParticleNumberSectorStatevectorEvaluator(
                ansatz,
                num_spatial_orbitals=hamiltonian.num_spatial_orbitals,
                num_electrons=hamiltonian.num_electrons,
            )
            sector_evaluator.prepare_operators(
                {"hamiltonian": hamiltonian.qubit_hamiltonian}
            )
            self._evaluator = sector_evaluator
        else:
            self._evaluator = StatevectorEvaluator(ansatz)

    @property
    def evaluation(self) -> EvaluationName:
        """Selected expectation-value evaluation path."""

        return self._evaluation

    @property
    def problem(self) -> ElectronicStructureProblem:
        """Prepared electronic-structure problem."""

        return self._problem

    @property
    def ansatz(self) -> UCCSDAnsatz:
        """Parameterized ansatz shared by optimization and final evaluation."""

        return self._ansatz

    @property
    def implementation(self) -> ParameterImplementation:
        return self._implementation

    @property
    def ordering(self) -> ExcitationOrdering:
        return self._ordering

    @property
    def optimizer(self) -> OptimizerName:
        return self._optimizer

    @property
    def optimizer_options(self) -> Mapping[str, Any]:
        """Read-only optimizer-specific settings."""

        return self._optimizer_options

    def run(self, initial_parameters: ArrayLike | None = None) -> VQEResult:
        """Optimize the ansatz and evaluate energy and all observables."""

        parameter_layout = self._ansatz.parameter_layout
        if initial_parameters is None:
            working_parameters = np.zeros(
                parameter_layout.num_parameters,
                dtype=float,
            )
        else:
            working_parameters = parameter_layout.validate_vector(
                initial_parameters
            )

        hamiltonian = self._problem.hamiltonian

        def objective(parameters: np.ndarray) -> float:
            qubit_energy = self._evaluator.expectation_value(
                parameters,
                hamiltonian.qubit_hamiltonian,
            )
            return hamiltonian.energy_offset + qubit_energy

        optimizer = self._build_optimizer()
        if isinstance(optimizer, BFGSOptimizer):
            def gradient(parameters: np.ndarray) -> np.ndarray:
                return self._evaluator.gradient(
                    parameters, hamiltonian.qubit_hamiltonian
                )

            optimization_result = optimizer.minimize(
                objective, working_parameters, jac=gradient
            )
        else:
            optimization_result = optimizer.minimize(objective, working_parameters)
        canonical_parameters = parameter_layout.canonicalize(
            optimization_result.parameters
        )
        return self._final_result(
            canonical_parameters,
            optimization_result,
        )

    def _build_optimizer(self) -> SequentialOptimizer | BFGSOptimizer:
        if self._optimizer == "sequential":
            return SequentialOptimizer(**dict(self._optimizer_options))
        return BFGSOptimizer(options=self._optimizer_options)

    def _final_result(
        self,
        canonical_parameters: ArrayLike,
        optimization_result: OptimizationResult,
    ) -> VQEResult:
        hamiltonian = self._problem.hamiltonian
        observable_results = self._problem.observables

        energy_key = "__eclair_qubit_energy__"
        while energy_key in observable_results:
            energy_key = f"_{energy_key}"
        operators = {energy_key: hamiltonian.qubit_hamiltonian}
        operators.update(
            {
                name: observable.qubit_operator
                for name, observable in observable_results.items()
            }
        )
        evaluation = self._evaluator.evaluate(
            canonical_parameters,
            operators,
        )
        qubit_energy = evaluation.expectation_values[energy_key]
        observables = {
            name: evaluation.expectation_values[name] + observable.core_offset
            for name, observable in observable_results.items()
        }
        total_energy = qubit_energy + hamiltonian.energy_offset

        return VQEResult(
            energy=total_energy,
            qubit_energy=qubit_energy,
            energy_offset=hamiltonian.energy_offset,
            parameters=canonical_parameters,
            parameter_metadata=self._ansatz.parameter_layout.metadata,
            observables=observables,
            implementation=self._implementation,
            excitation_ordering=self._ordering,
            optimizer=self._optimizer,
            success=optimization_result.success,
            message=optimization_result.message,
            num_function_evaluations=(
                optimization_result.num_function_evaluations
            ),
            num_iterations=optimization_result.num_iterations,
            optimization_history=optimization_result.history,
            frozen_core_orbitals=(
                self._problem.active_space.frozen_core_orbitals
            ),
        )
