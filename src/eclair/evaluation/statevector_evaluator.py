"""Deterministic expectation values from Qiskit statevectors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_algorithms.gradients import ReverseEstimatorGradient
from scipy.sparse import csr_matrix

from ..circuits import UCCSDAnsatz


def _validated_tolerance(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("validation_tolerance must be a non-negative real number.")
    tolerance = float(value)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("validation_tolerance must be finite and non-negative.")
    return tolerance


@dataclass(frozen=True, slots=True)
class StatevectorEvaluation:
    """One generated state and all operator expectations evaluated on it."""

    statevector: Statevector
    expectation_values: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.statevector, Statevector):
            raise TypeError("statevector must be a Qiskit Statevector instance.")
        values: dict[str, float] = {}
        for name, value in self.expectation_values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Expectation-value names must be non-empty strings.")
            numeric_value = float(value)
            if not np.isfinite(numeric_value):
                raise ValueError("Expectation values must be finite.")
            values[name] = numeric_value
        object.__setattr__(self, "expectation_values", MappingProxyType(values))


class StatevectorEvaluator:
    """Bind an ansatz explicitly and evaluate Hermitian qubit operators."""

    __slots__ = (
        "_ansatz",
        "_gradient_evaluator",
        "_validated_operator_cache",
        "_validation_tolerance",
    )

    def __init__(
        self,
        ansatz: UCCSDAnsatz,
        *,
        validation_tolerance: float = 1.0e-10,
    ) -> None:
        if not isinstance(ansatz, UCCSDAnsatz):
            raise TypeError("ansatz must be a UCCSDAnsatz instance.")
        self._ansatz = ansatz
        self._gradient_evaluator: ReverseEstimatorGradient | None = None
        self._validation_tolerance = _validated_tolerance(validation_tolerance)
        self._validated_operator_cache: dict[int, SparsePauliOp] = {}

    @property
    def ansatz(self) -> UCCSDAnsatz:
        """Parameterized ansatz evaluated by this instance."""

        return self._ansatz

    @property
    def validation_tolerance(self) -> float:
        """Tolerance for Hermiticity and residual imaginary parts."""

        return self._validation_tolerance

    def statevector(self, parameters: ArrayLike) -> Statevector:
        """Bind a numerical vector in layout order and generate its state."""

        bound_circuit = self._ansatz.assign_parameters(parameters)
        return Statevector.from_instruction(bound_circuit)

    def expectation_value(
        self,
        parameters: ArrayLike,
        operator: SparsePauliOp,
    ) -> float:
        """Evaluate one Hermitian qubit operator."""

        evaluation = self.evaluate(parameters, {"operator": operator})
        return evaluation.expectation_values["operator"]

    def evaluate(
        self,
        parameters: ArrayLike,
        operators: Mapping[str, SparsePauliOp],
    ) -> StatevectorEvaluation:
        """Generate one state and evaluate every named operator on that state."""

        validated_operators = self._validated_operators(operators)
        statevector = self.statevector(parameters)
        expectation_values = {
            name: self._real_expectation_value(statevector, operator, name=name)
            for name, operator in validated_operators
        }
        return StatevectorEvaluation(
            statevector=statevector,
            expectation_values=expectation_values,
        )

    def gradient(
        self,
        parameters: ArrayLike,
        operator: SparsePauliOp,
    ) -> NDArray[np.float64]:
        """Return the analytic expectation gradient in ParameterLayout order.

        Reverse-mode differentiation uses full Qiskit statevectors, including
        when inherited by the particle-number-sector evaluator. Polar entries
        differentiate phase and signed magnitude; Trotter entries differentiate
        imaginary and real parts. No coordinate canonicalization is performed.
        """

        layout = self._ansatz.parameter_layout
        bindings = layout.parameter_bindings(parameters)
        self._validated_operators({"operator": operator})
        if not np.all(np.isfinite(operator.coeffs)):
            raise ValueError("Operator coefficients must be finite.")
        if layout.num_parameters == 0:
            return np.empty(0, dtype=float)
        if self._gradient_evaluator is None:
            self._gradient_evaluator = ReverseEstimatorGradient()

        circuit = self._ansatz.circuit
        # Qiskit binds values in circuit order, but requests derivatives in the
        # explicitly supplied order. These orders differ for polar parameters.
        circuit_values = [bindings[parameter] for parameter in circuit.parameters]
        result = self._gradient_evaluator.run(
            [circuit],
            [operator],
            [circuit_values],
            parameters=[layout.parameters],
        ).result()
        gradient = np.array(result.gradients[0], dtype=float, copy=True)
        if not np.all(np.isfinite(gradient)):
            raise ValueError("Expectation gradient must contain only finite values.")
        return gradient

    def _validated_operators(
        self,
        operators: Mapping[str, SparsePauliOp],
    ) -> tuple[tuple[str, SparsePauliOp], ...]:
        if not isinstance(operators, Mapping):
            raise TypeError("operators must be a mapping of names to SparsePauliOp.")

        validated: list[tuple[str, SparsePauliOp]] = []
        for name, operator in operators.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Operator names must be non-empty strings.")
            if not isinstance(operator, SparsePauliOp):
                raise TypeError(
                    f"Operator {name!r} must be a SparsePauliOp instance."
                )
            if operator.num_qubits != self._ansatz.num_qubits:
                raise ValueError(
                    f"Operator {name!r} has {operator.num_qubits} qubits; "
                    f"the ansatz has {self._ansatz.num_qubits}."
                )
            cache_key = id(operator)
            if self._validated_operator_cache.get(cache_key) is not operator:
                anti_hermitian_part = (
                    operator - operator.adjoint()
                ).simplify(atol=self._validation_tolerance)
                if np.any(
                    np.abs(anti_hermitian_part.coeffs)
                    > self._validation_tolerance
                ):
                    raise ValueError(f"Operator {name!r} must be Hermitian.")
                self._validated_operator_cache[cache_key] = operator
            validated.append((name, operator))
        return tuple(validated)

    def _real_expectation_value(
        self,
        statevector: Statevector,
        operator: SparsePauliOp,
        *,
        name: str,
    ) -> float:
        value = complex(statevector.expectation_value(operator))
        if not np.isfinite(value.real) or not np.isfinite(value.imag):
            raise ValueError(f"Expectation value for {name!r} is not finite.")
        if abs(value.imag) > self._validation_tolerance:
            raise ValueError(
                f"Expectation value for {name!r} has residual imaginary part "
                f"{value.imag}."
            )
        return float(value.real)


class ParticleNumberSectorStatevectorEvaluator(StatevectorEvaluator):
    """Evaluate operators in a fixed active-space ``(N_alpha, N_beta)`` sector.

    This uses ECLAIR's Jordan-Wigner convention: alpha orbitals occupy qubits
    ``0 .. m-1`` and beta orbitals occupy qubits ``m .. 2*m-1``. Qubit zero is
    the least significant bit of a statevector index. Counts refer to the
    active space after frozen-core contraction and must match the ansatz.

    Only expectation evaluation is reduced. The complete Qiskit statevector
    is still generated, and a full sparse operator matrix is constructed once
    before its sector block is cached. Operator mutations invalidate that
    operator's cache. States outside the sector are rejected, not normalized
    after projection. Conserving total particle number alone is insufficient.
    """

    __slots__ = ("_sector_indices", "_sector_operator_cache")

    def __init__(
        self,
        ansatz: UCCSDAnsatz,
        *,
        num_spatial_orbitals: int,
        num_electrons: tuple[int, int],
        validation_tolerance: float = 1.0e-10,
    ) -> None:
        super().__init__(ansatz, validation_tolerance=validation_tolerance)
        if isinstance(num_spatial_orbitals, (bool, np.bool_)) or not isinstance(
            num_spatial_orbitals, Integral
        ):
            raise TypeError("num_spatial_orbitals must be a non-negative integer.")
        size = int(num_spatial_orbitals)
        if size < 0:
            raise ValueError("num_spatial_orbitals must be non-negative.")
        if not isinstance(num_electrons, tuple) or len(num_electrons) != 2:
            raise TypeError("num_electrons must be a tuple (n_alpha, n_beta).")
        for count in num_electrons:
            if isinstance(count, (bool, np.bool_)) or not isinstance(
                count, Integral
            ):
                raise TypeError("Each electron count must be an integer.")
            if not 0 <= count <= size:
                raise ValueError("Each electron count must be between 0 and m.")
        electrons = (int(num_electrons[0]), int(num_electrons[1]))
        reference = ansatz.reference_state
        if (
            2 * size != ansatz.num_qubits
            or size != reference.num_spatial_orbitals
            or electrons != reference.num_electrons
        ):
            raise ValueError("Active-space sizes must match the ansatz reference.")

        alpha_masks, beta_masks = (
            tuple(
                sum(1 << p for p in occ)
                for occ in combinations(range(size), n)
            )
            for n in electrons
        )
        self._sector_indices = np.fromiter(
            (
                alpha | (beta << size)
                for alpha in alpha_masks
                for beta in beta_masks
            ),
            dtype=np.intp,
            count=len(alpha_masks) * len(beta_masks),
        )
        self._sector_indices.setflags(write=False)
        self._sector_operator_cache: dict[
            int, tuple[SparsePauliOp, csr_matrix]
        ] = {}

    @property
    def sector_indices(self) -> NDArray[np.intp]:
        """Copy of the Qiskit basis indices, with alpha occupations outermost."""

        indices = self._sector_indices.copy()
        indices.setflags(write=False)
        return indices

    def prepare_operators(self, operators: Mapping[str, SparsePauliOp]) -> None:
        """Validate and cache sector matrices without generating a state."""

        self._sector_operators(operators)

    def _sector_operators(
        self,
        operators: Mapping[str, SparsePauliOp],
    ) -> tuple[tuple[str, csr_matrix], ...]:
        matrices: list[tuple[str, csr_matrix]] = []
        for name, operator in self._validated_operators(operators):
            key = id(operator)
            cached = self._sector_operator_cache.get(key)
            if cached is not None:
                snapshot, _ = cached
                unchanged = all(
                    np.array_equal(current, previous)
                    for current, previous in (
                        (operator.coeffs, snapshot.coeffs),
                        (operator.paulis.x, snapshot.paulis.x),
                        (operator.paulis.z, snapshot.paulis.z),
                        (operator.paulis.phase, snapshot.paulis.phase),
                    )
                )
                if not unchanged:
                    del self._sector_operator_cache[key]
                    cached = None
            if cached is None:
                # Revalidate after mutation or a failed matrix construction;
                # the base validator also caches operators by identity.
                self._validated_operator_cache.pop(key, None)
                self._validated_operators({name: operator})
                if not np.all(np.isfinite(operator.coeffs)):
                    raise ValueError(
                        f"Operator {name!r} must have finite coefficients."
                    )
                full_matrix = operator.to_matrix(sparse=True).tocsr()
                indices = self._sector_indices
                sector_matrix = full_matrix[indices, :][:, indices].tocsr()
                del full_matrix
                if not np.all(np.isfinite(sector_matrix.data)):
                    raise ValueError(f"Sector matrix for {name!r} is not finite.")
                cached = (operator.copy(), sector_matrix)
                self._sector_operator_cache[key] = cached
            matrices.append((name, cached[1]))
        return tuple(matrices)

    def evaluate(
        self,
        parameters: ArrayLike,
        operators: Mapping[str, SparsePauliOp],
    ) -> StatevectorEvaluation:
        """Generate one state and reuse its sector amplitudes for all operators."""

        matrices = self._sector_operators(operators)
        statevector = self.statevector(parameters)
        coefficients = statevector.data[self._sector_indices]
        sector_norm = float(np.vdot(coefficients, coefficients).real)
        if (
            not np.isfinite(sector_norm)
            or abs(1.0 - sector_norm) > self.validation_tolerance
        ):
            raise ValueError(
                "State is outside the requested particle-number sector or is "
                f"not normalized: sector probability is {sector_norm}."
            )

        expectation_values: dict[str, float] = {}
        for name, matrix in matrices:
            value = complex(np.vdot(coefficients, matrix @ coefficients))
            if not np.isfinite(value.real) or not np.isfinite(value.imag):
                raise ValueError(f"Expectation value for {name!r} is not finite.")
            if abs(value.imag) > self.validation_tolerance:
                raise ValueError(
                    f"Expectation value for {name!r} has residual imaginary part "
                    f"{value.imag}."
                )
            expectation_values[name] = float(value.real)
        return StatevectorEvaluation(
            statevector=statevector,
            expectation_values=expectation_values,
        )
