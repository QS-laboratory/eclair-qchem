"""Exact ordered excitation products on ffsim's determinant state vectors."""

from __future__ import annotations

from dataclasses import dataclass

import ffsim
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.linalg import LinearOperator

from ..circuits import UCCSDAnsatz
from ..excitations import Excitation
from ..parameter_layout import ParameterLayout


@dataclass(frozen=True, slots=True)
class _ExcitationRotation:
    """One fermionic monomial, its adjoint, and the support of their square."""

    operator: LinearOperator
    active: NDArray[np.intp]

    @classmethod
    def compile(
        cls, excitation: Excitation, nelec: tuple[int, int]
    ) -> _ExcitationRotation:
        norb = excitation.num_spatial_orbitals
        # Preserve ECLAIR's left-to-right operator order, including fermionic signs.
        term = tuple(
            ffsim.cre(index >= norb, index % norb)
            for index in excitation.creation_indices
        ) + tuple(
            ffsim.des(index >= norb, index % norb)
            for index in excitation.annihilation_indices
        )
        operator = ffsim.linear_operator(
            ffsim.FermionOperator({term: 1.0}), norb=norb, nelec=nelec
        )
        # A monomial with disjoint occupied/virtual indices connects disjoint
        # determinant pairs. Each nonzero row has exactly one entry, +/-1.
        # Thus acting on ones identifies the support of P = A†A + AA†.
        ones = np.ones(operator.shape[0], dtype=complex)
        active = np.flatnonzero(
            (operator @ ones != 0) | (operator.rmatvec(ones) != 0)
        )
        active.setflags(write=False)
        return cls(operator, active)

    def apply_in_place(self, vec: NDArray[np.complex128], amplitude: complex) -> None:
        r"""Apply exp(tau A - tau* A†) using its exact two-level action.

        For G = tau A - tau* A† and r = |tau|, G² = -r² P. Hence
        exp(G) = I + (cos(r)-1)P + sin(r)/r G. There is no exponential
        approximation or additional Trotter splitting in this operation.
        """
        magnitude = abs(amplitude)
        if magnitude == 0.0:
            return
        if not np.isfinite(magnitude):
            raise ValueError("Excitation amplitude magnitude must be finite.")
        forward = self.operator @ vec
        backward = self.operator.rmatvec(vec)
        coupling = (amplitude / magnitude) * np.sin(magnitude)
        vec[self.active] *= np.cos(magnitude)
        vec += coupling * forward - coupling.conjugate() * backward


@dataclass(frozen=True, slots=True)
class _ExcitationStep:
    """One bound rotation and its coordinates in the source ParameterLayout.

    The signed magnitude multiplies a unit complex phase. Trotter steps have
    fixed phases (1j or 1) and no phase parameter; Polar steps have both.
    """

    rotation: _ExcitationRotation
    phase: complex
    magnitude: float
    magnitude_index: int
    phase_index: int | None = None

    @property
    def amplitude(self) -> complex:
        return self.magnitude * self.phase


@dataclass(frozen=True, slots=True)
class _BoundUCCSDOp:
    ansatz: FfsimUCCSDAnsatz
    parameters: NDArray[np.float64]

    def _apply_unitary_(
        self,
        vec: np.ndarray,
        norb: int,
        nelec: int | tuple[int, int],
        copy: bool,
    ) -> NDArray[np.complex128]:
        if norb != self.ansatz.norb or nelec != self.ansatz.nelec:
            raise ValueError("ffsim sector must match the compiled ansatz.")
        return self.ansatz._evolve(vec, self.parameters, copy=copy)


class FfsimUCCSDAnsatz:
    """Compile the excitation metadata of an unmodified ECLAIR UCCSDAnsatz.

    This executes the same ordered polar/Trotter factors, not ffsim's
    exponential of the summed UCCSD generator. The source QuantumCircuit is
    kept for comparison; gates manually added to it are not interpreted.
    State vectors use ffsim's (N_alpha, N_beta) determinant ordering.
    """

    def __init__(self, ansatz: UCCSDAnsatz) -> None:
        if not isinstance(ansatz, UCCSDAnsatz):
            raise TypeError("ansatz must be a UCCSDAnsatz instance.")
        reference = ansatz.reference_state
        if (
            ansatz.parameter_layout.excitations != ansatz.excitations
            or ansatz.parameter_layout.implementation != ansatz.implementation
            or ansatz.implementation not in ("polar", "trotter")
            or ansatz.num_qubits != 2 * reference.num_spatial_orbitals
            or any(
                excitation.num_spatial_orbitals != reference.num_spatial_orbitals
                for excitation in ansatz.excitations
            )
        ):
            raise ValueError("Inconsistent ansatz, reference, or parameter metadata.")
        self._ansatz = ansatz
        self._norb = reference.num_spatial_orbitals
        self._nelec = reference.num_electrons
        self._basis_indices = tuple(
            int(index)
            for index in ffsim.addresses_to_strings(
                np.arange(ffsim.dim(self.norb, self.nelec)), self.norb, self.nelec
            )
        )
        reference_vector = np.zeros(self.dimension, dtype=complex)
        try:
            reference_vector[self._basis_indices.index(reference.basis_index)] = 1.0
        except ValueError as error:
            raise ValueError("Reference is outside the requested electron sector.") from error
        reference_vector.setflags(write=False)
        self._reference_vector = reference_vector
        self._rotations = tuple(
            _ExcitationRotation.compile(excitation, self.nelec)
            for excitation in ansatz.excitations
        )

    @property
    def qiskit_ansatz(self) -> UCCSDAnsatz:
        return self._ansatz

    @property
    def parameter_layout(self) -> ParameterLayout:
        return self._ansatz.parameter_layout

    @property
    def norb(self) -> int:
        return self._norb

    @property
    def nelec(self) -> tuple[int, int]:
        return self._nelec

    @property
    def dimension(self) -> int:
        return len(self._basis_indices)

    @property
    def basis_indices(self) -> tuple[int, ...]:
        """Qiskit little-endian basis indices in ffsim vector order."""
        return self._basis_indices

    def assign_parameters(self, values: ArrayLike) -> _BoundUCCSDOp:
        """Return an operator accepted by ``ffsim.apply_unitary``."""
        return _BoundUCCSDOp(self, self.parameter_layout.validate_vector(values))

    def apply(
        self, vec: ArrayLike, parameters: ArrayLike, *, copy: bool = True
    ) -> NDArray[np.complex128]:
        """Apply all excitations to an arbitrary sector vector (without preparing HF)."""
        return ffsim.apply_unitary(
            np.asarray(vec), self.assign_parameters(parameters),
            norb=self.norb, nelec=self.nelec, copy=copy,
        )

    def statevector(self, parameters: ArrayLike) -> ffsim.StateVector:
        """Prepare the source reference and evolve entirely inside its sector."""
        return ffsim.StateVector(
            self.apply(self._reference_vector, parameters), self.norb, self.nelec
        )

    def rotation_steps(self, parameters: ArrayLike) -> tuple[_ExcitationStep, ...]:
        """Bind factors in application order for evolution and differentiation.

        Coordinates retain their signed working values. Returned steps share
        the compiled operators, which must be treated as immutable.
        """
        values = self.parameter_layout.validate_vector(parameters)
        steps = []
        for excitation, rotation in zip(self._ansatz.excitations, self._rotations, strict=True):
            indices = self.parameter_layout.parameter_slice(excitation)
            first, second = values[indices]
            offset = indices.start
            if self._ansatz.implementation == "polar":
                steps.append(_ExcitationStep(
                    rotation, np.exp(1j * first), float(second), offset + 1, offset
                ))
            else:
                # Circuit append order: imaginary first, then real.
                steps.append(_ExcitationStep(rotation, 1j, float(first), offset))
                steps.append(_ExcitationStep(rotation, 1.0, float(second), offset + 1))
        return tuple(steps)

    def _evolve(
        self, vec: np.ndarray, parameters: NDArray[np.float64], *, copy: bool
    ) -> NDArray[np.complex128]:
        if not isinstance(copy, (bool, np.bool_)):
            raise TypeError("copy must be a boolean.")
        if vec.shape != (self.dimension,):
            raise ValueError(f"Expected a sector vector of shape ({self.dimension},).")
        if not np.issubdtype(vec.dtype, np.number):
            raise TypeError("State vector must contain numeric values.")
        if not np.all(np.isfinite(vec)):
            raise ValueError("State vector must be finite.")
        result = np.asarray(vec, dtype=complex)
        if copy or not result.flags.writeable:
            result = result.copy()
        for step in self.rotation_steps(parameters):
            step.rotation.apply_in_place(result, step.amplitude)
        return result
