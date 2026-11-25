"""Independent ffsim VQE entry point using ECLAIR's existing optimizers."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..circuits import UCCSDAnsatz, build_uccsd_ansatz
from ..electronic_structure import ElectronicStructureProblem
from ..excitations import ExcitationOrdering
from ..optimization import BFGSOptimizer, SequentialOptimizer
from ..parameter_layout import ParameterImplementation
from ..results import VQEResult
from ..solver import OptimizerName, SUPPORTED_OPTIMIZERS
from .ansatz import FfsimUCCSDAnsatz
from .evaluator import FfsimEvaluator


def _polar_from_cartesian(parameters: np.ndarray) -> np.ndarray:
    """Convert (imaginary, real) pairs without rounding small amplitudes away."""
    polar = np.empty_like(parameters, dtype=float)
    polar[::2] = np.arctan2(parameters[::2], parameters[1::2])
    polar[1::2] = np.hypot(parameters[::2], parameters[1::2])
    # The phase at exactly zero is arbitrary; choose zero for reproducibility.
    polar[::2][polar[1::2] == 0.0] = 0.0
    return polar


class FfsimComplexUCCSDVQE:
    """Optimize the ordered ECLAIR ansatz entirely inside its electron sector.

    The problem, public parameter layout, optimizers, offsets,
    canonicalization, and result format are shared with the Qiskit workflow.
    The original solver is not subclassed, modified, or patched.

    BFGS receives analytic gradients evaluated entirely in the electron
    sector and optimizes imaginary/real amplitude pairs for both ansatzes.
    Polar initial parameters, callbacks and final results retain their
    phase/magnitude layout. Sequential optimization uses only energy
    evaluations in the original layout coordinates.
    """

    def __init__(
        self,
        problem: ElectronicStructureProblem,
        *,
        implementation: ParameterImplementation = "polar",
        ordering: ExcitationOrdering = "spin_blocks",
        optimizer: OptimizerName = "sequential",
        optimizer_options: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(problem, ElectronicStructureProblem):
            raise TypeError("problem must be an ElectronicStructureProblem instance.")
        if optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer {optimizer!r}.")
        if optimizer_options is None:
            options: dict[str, Any] = {}
        elif not isinstance(optimizer_options, Mapping):
            raise TypeError("optimizer_options must be a mapping or None.")
        else:
            options = dict(optimizer_options)
            if not all(isinstance(name, str) for name in options):
                raise TypeError("Every optimizer option name must be a string.")
        self._problem = problem
        self._optimizer = optimizer
        self._optimizer_options = MappingProxyType(options)
        self._ansatz = build_uccsd_ansatz(
            problem.hamiltonian.num_spatial_orbitals,
            problem.hamiltonian.num_electrons,
            implementation=implementation,
            excitation_ordering=ordering,
        )
        self._ffsim_ansatz = FfsimUCCSDAnsatz(self._ansatz)
        self._evaluator = FfsimEvaluator(self._ffsim_ansatz)
        self._evaluator.prepare_operators({"hamiltonian": problem.hamiltonian.qubit_hamiltonian})

    @property
    def problem(self) -> ElectronicStructureProblem:
        return self._problem

    @property
    def ansatz(self) -> UCCSDAnsatz:
        """Original Qiskit ansatz and its authoritative parameter metadata."""
        return self._ansatz

    @property
    def ffsim_ansatz(self) -> FfsimUCCSDAnsatz:
        return self._ffsim_ansatz

    @property
    def implementation(self) -> ParameterImplementation:
        return self._ansatz.implementation

    @property
    def ordering(self) -> ExcitationOrdering:
        return self._ansatz.excitation_ordering

    @property
    def optimizer(self) -> OptimizerName:
        return self._optimizer

    @property
    def optimizer_options(self) -> Mapping[str, Any]:
        return self._optimizer_options

    def run(self, initial_parameters: ArrayLike | None = None) -> VQEResult:
        layout = self._ansatz.parameter_layout
        parameters = (
            np.zeros(layout.num_parameters)
            if initial_parameters is None
            else layout.validate_vector(initial_parameters)
        )
        hamiltonian = self._problem.hamiltonian
        cartesian_polar = self._optimizer == "bfgs" and self.implementation == "polar"
        working_parameters = parameters
        if cartesian_polar:
            amplitudes = layout.complex_amplitudes(parameters)
            working_parameters = np.empty_like(parameters)
            working_parameters[::2] = amplitudes.imag
            working_parameters[1::2] = amplitudes.real

        def ansatz_parameters(values: np.ndarray) -> np.ndarray:
            return _polar_from_cartesian(values) if cartesian_polar else values

        def objective(values: np.ndarray) -> float:
            return hamiltonian.energy_offset + self._evaluator.expectation_value(
                ansatz_parameters(values), hamiltonian.qubit_hamiltonian
            )

        options = dict(self._optimizer_options)
        callback = options.get("callback")
        if cartesian_polar and callable(callback):
            def report_polar(iteration, values, energy):
                callback(iteration, _polar_from_cartesian(values), energy)

            options["callback"] = report_polar
        # Leave invalid callbacks untouched so the optimizer validates them.
        optimizer = (
            SequentialOptimizer(**options)
            if self._optimizer == "sequential"
            else BFGSOptimizer(options=options)
        )
        if isinstance(optimizer, BFGSOptimizer):
            evaluate_gradient = (
                self._evaluator.gradient_cartesian
                if cartesian_polar else self._evaluator.gradient
            )

            def gradient(values: np.ndarray) -> np.ndarray:
                return evaluate_gradient(
                    ansatz_parameters(values), hamiltonian.qubit_hamiltonian
                )

            optimized = optimizer.minimize(objective, working_parameters, jac=gradient)
        else:
            optimized = optimizer.minimize(objective, parameters)
        canonical = layout.canonicalize(ansatz_parameters(optimized.parameters))
        energy_key = "__eclair_qubit_energy__"
        while energy_key in self._problem.observables:
            energy_key = f"_{energy_key}"
        operators = {energy_key: hamiltonian.qubit_hamiltonian}
        operators.update({
            name: observable.qubit_operator
            for name, observable in self._problem.observables.items()
        })
        evaluation = self._evaluator.evaluate(canonical, operators)
        qubit_energy = evaluation.expectation_values[energy_key]
        return VQEResult(
            energy=qubit_energy + hamiltonian.energy_offset,
            qubit_energy=qubit_energy,
            energy_offset=hamiltonian.energy_offset,
            parameters=canonical,
            parameter_metadata=layout.metadata,
            observables={
                name: evaluation.expectation_values[name] + observable.core_offset
                for name, observable in self._problem.observables.items()
            },
            implementation=self.implementation,
            excitation_ordering=self.ordering,
            optimizer=self.optimizer,
            success=optimized.success,
            message=optimized.message,
            num_function_evaluations=optimized.num_function_evaluations,
            num_iterations=optimized.num_iterations,
            optimization_history=optimized.history,
            frozen_core_orbitals=self._problem.active_space.frozen_core_orbitals,
        )
