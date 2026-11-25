"""Evaluate the existing qubit operators on ffsim sector states."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType

import ffsim
import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit.quantum_info import SparsePauliOp
from scipy.sparse import coo_matrix, csr_matrix

from ..circuits import UCCSDAnsatz
from .ansatz import FfsimUCCSDAnsatz
from .gradients import reverse_gradient


@dataclass(frozen=True, slots=True)
class FfsimEvaluation:
    """One sector state and named, real expectation values."""

    statevector: ffsim.StateVector
    expectation_values: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "expectation_values", MappingProxyType(dict(self.expectation_values))
        )


class FfsimEvaluator:
    """Compile and cache P O P directly from the existing SparsePauliOp.

    Using the supplied qubit operators preserves ECLAIR's coefficient
    thresholds and complex-integral conventions. Neither a full 2**n state
    nor a full-space operator matrix is constructed. Individual Pauli terms
    need not conserve electron number. Mutations invalidate cached operators.
    """

    def __init__(
        self,
        ansatz: UCCSDAnsatz | FfsimUCCSDAnsatz,
        *,
        validation_tolerance: float = 1.0e-10,
    ) -> None:
        if isinstance(validation_tolerance, (bool, np.bool_)) or not isinstance(
            validation_tolerance, Real
        ):
            raise TypeError("validation_tolerance must be a non-negative real number.")
        tolerance = float(validation_tolerance)
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("validation_tolerance must be finite and non-negative.")
        self._ansatz = (
            ansatz if isinstance(ansatz, FfsimUCCSDAnsatz) else FfsimUCCSDAnsatz(ansatz)
        )
        self._tolerance = tolerance
        self._addresses = {
            bits: address for address, bits in enumerate(self._ansatz.basis_indices)
        }
        # Retain the original object as well as a snapshot to avoid id reuse.
        self._cache: dict[int, tuple[SparsePauliOp, SparsePauliOp, csr_matrix]] = {}

    @property
    def ansatz(self) -> FfsimUCCSDAnsatz:
        return self._ansatz

    @property
    def validation_tolerance(self) -> float:
        return self._tolerance

    def statevector(self, parameters: ArrayLike) -> ffsim.StateVector:
        return self._ansatz.statevector(parameters)

    def prepare_operators(self, operators: Mapping[str, SparsePauliOp]) -> None:
        """Validate and cache sector operators before optimization."""
        self._operators(operators)

    def expectation_value(self, parameters: ArrayLike, operator: SparsePauliOp) -> float:
        return self.evaluate(parameters, {"operator": operator}).expectation_values["operator"]

    def gradient(
        self, parameters: ArrayLike, operator: SparsePauliOp
    ) -> NDArray[np.float64]:
        """Return an analytic gradient in the signed ParameterLayout coordinates.

        Both state generation and reverse differentiation stay in the fixed
        electron sector. Polar entries are phase and signed magnitude;
        Trotter entries are imaginary and real parts. No canonicalization
        or finite differencing is used.
        """
        return self._gradient(parameters, operator, cartesian=False)

    def gradient_cartesian(
        self, parameters: ArrayLike, operator: SparsePauliOp
    ) -> NDArray[np.float64]:
        """Return derivatives with respect to imaginary and real amplitudes.

        Input ``parameters`` still uses the ansatz's ParameterLayout: Polar
        inputs are (phase, signed magnitude), Trotter inputs are (imaginary,
        real). Output pairs are (dE/dimaginary, dE/dreal) for either ansatz.
        Both directions are evaluated directly, including at zero amplitude;
        no division of a phase gradient by its magnitude is performed.
        """
        return self._gradient(parameters, operator, cartesian=True)

    def _gradient(
        self, parameters: ArrayLike, operator: SparsePauliOp, *, cartesian: bool
    ) -> NDArray[np.float64]:
        values = self._ansatz.parameter_layout.validate_vector(parameters)
        ((_, matrix),) = self._operators({"operator": operator})
        state = self.statevector(values)
        self._validate_state(state.vec)
        gradient = reverse_gradient(
            state.vec, matrix, self._ansatz.rotation_steps(values),
            num_parameters=values.size, cartesian=cartesian,
        )
        if not np.all(np.isfinite(gradient)):
            raise ValueError("Expectation gradient must contain only finite values.")
        return gradient

    def evaluate(
        self, parameters: ArrayLike, operators: Mapping[str, SparsePauliOp]
    ) -> FfsimEvaluation:
        matrices = self._operators(operators)
        state = self.statevector(parameters)
        self._validate_state(state.vec)
        values: dict[str, float] = {}
        for name, matrix in matrices:
            value = complex(np.vdot(state.vec, matrix @ state.vec))
            if not np.isfinite(value):
                raise ValueError(f"Expectation value for {name!r} must be finite.")
            if abs(value.imag) > self._tolerance:
                raise ValueError(
                    f"Expectation value for {name!r} has residual imaginary "
                    f"part {value.imag}."
                )
            values[name] = float(value.real)
        return FfsimEvaluation(state, values)

    def _validate_state(self, vec: NDArray[np.complex128]) -> None:
        norm = float(np.vdot(vec, vec).real)
        if not np.isfinite(norm) or abs(norm - 1.0) > self._tolerance:
            raise ValueError(f"State vector is not normalized: norm squared is {norm}.")

    def _operators(
        self, operators: Mapping[str, SparsePauliOp]
    ) -> tuple[tuple[str, csr_matrix], ...]:
        if not isinstance(operators, Mapping):
            raise TypeError("operators must be a mapping of names to SparsePauliOp.")
        matrices = []
        for name, operator in operators.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Operator names must be non-empty strings.")
            if not isinstance(operator, SparsePauliOp):
                raise TypeError(f"Operator {name!r} must be a SparsePauliOp.")
            if operator.num_qubits != 2 * self._ansatz.norb:
                raise ValueError(f"Operator {name!r} has the wrong number of qubits.")
            cached = self._cache.get(id(operator))
            if cached is not None:
                _, snapshot, matrix = cached
                if (
                    snapshot.paulis == operator.paulis
                    and np.array_equal(snapshot.coeffs, operator.coeffs)
                ):
                    matrices.append((name, matrix))
                    continue
                del self._cache[id(operator)]
            if not np.all(np.isfinite(operator.coeffs)):
                raise ValueError(f"Operator {name!r} must have finite coefficients.")
            anti = (operator - operator.adjoint()).simplify(atol=self._tolerance)
            if np.any(np.abs(anti.coeffs) > self._tolerance):
                raise ValueError(f"Operator {name!r} must be Hermitian.")
            matrix = self._project(operator)
            if not np.all(np.isfinite(matrix.data)):
                raise ValueError(f"Sector matrix for {name!r} must be finite.")
            self._cache[id(operator)] = (operator, operator.copy(), matrix)
            matrices.append((name, matrix))
        return tuple(matrices)

    def _project(self, operator: SparsePauliOp) -> csr_matrix:
        rows: list[int] = []
        columns: list[int] = []
        entries: list[complex] = []
        for label, coefficient in operator.to_list():
            flip = sum(1 << q for q, p in enumerate(reversed(label)) if p in "XY")
            parity = sum(1 << q for q, p in enumerate(reversed(label)) if p in "YZ")
            # Y|b> = i*(-1)**b |1-b>; q0 is the least significant bit.
            coefficient *= 1j ** label.count("Y")
            for source, bits in enumerate(self._ansatz.basis_indices):
                target = self._addresses.get(bits ^ flip)
                if target is not None:
                    sign = -1 if (bits & parity).bit_count() % 2 else 1
                    rows.append(target)
                    columns.append(source)
                    entries.append(coefficient * sign)
        dimension = self._ansatz.dimension
        matrix = coo_matrix(
            (np.asarray(entries, dtype=complex), (rows, columns)),
            shape=(dimension, dimension),
        ).tocsr()
        matrix.eliminate_zeros()
        return matrix
