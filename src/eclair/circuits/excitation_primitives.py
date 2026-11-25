"""Shared Jordan-Wigner and Pauli-evolution circuit primitives."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterExpression
from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.operators import FermionicOp

from ..electronic_structure import jordan_wigner_map
from ..excitations import Excitation


RotationTime = float | ParameterExpression

_REAL_COEFFICIENT_ATOL = 1.0e-10


@dataclass(frozen=True, slots=True)
class ExcitationEvolutionOperators:
    """Hermitian qubit generators for real and imaginary amplitude parts.

    ``real_part_hamiltonian = i(A - A_dagger)`` gives
    ``exp(-i*x*H) = exp(x*(A-A_dagger))``.

    ``imaginary_part_hamiltonian = -(A + A_dagger)`` gives
    ``exp(-i*y*H) = exp(i*y*(A+A_dagger))``.
    """

    real_part_hamiltonian: SparsePauliOp
    imaginary_part_hamiltonian: SparsePauliOp


def validated_rotation_time(value: object, *, name: str) -> RotationTime:
    """Validate a finite real scalar or a symbolic Qiskit expression."""

    if isinstance(value, ParameterExpression):
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be real or a Qiskit ParameterExpression.")
    validated = float(value)
    if not np.isfinite(validated):
        raise ValueError(f"{name} must be finite.")
    return validated


def build_excitation_evolution_operators(
    excitation: Excitation,
) -> ExcitationEvolutionOperators:
    """Jordan-Wigner map the two Hermitian excitation generators."""

    if not isinstance(excitation, Excitation):
        raise TypeError("excitation must be an Excitation instance.")
    excitation_operator = FermionicOp(
        {excitation.fermionic_label: 1.0},
        num_spin_orbitals=2 * excitation.num_spatial_orbitals,
    )
    deexcitation_operator = excitation_operator.adjoint()
    real_part_hamiltonian = jordan_wigner_map(
        1.0j * (excitation_operator - deexcitation_operator)
    )
    imaginary_part_hamiltonian = jordan_wigner_map(
        -(excitation_operator + deexcitation_operator)
    )
    return ExcitationEvolutionOperators(
        real_part_hamiltonian=real_part_hamiltonian,
        imaginary_part_hamiltonian=imaginary_part_hamiltonian,
    )


def _validate_commuting_hermitian_paulis(operator: SparsePauliOp) -> None:
    coefficients = np.asarray(operator.coeffs, dtype=complex)
    if np.any(np.abs(coefficients.imag) > _REAL_COEFFICIENT_ATOL):
        raise ValueError("Pauli evolution requires a Hermitian qubit operator.")
    paulis = tuple(operator.paulis)
    for first_index, first in enumerate(paulis):
        for second in paulis[:first_index]:
            if not first.commutes(second):
                raise ValueError(
                    "Exact factorization requires mutually commuting Pauli terms."
                )


def append_commuting_pauli_evolution(
    circuit: QuantumCircuit,
    operator: SparsePauliOp,
    time: RotationTime,
) -> None:
    """Append exact ``exp(-i * time * operator)`` using standard gates.

    Every non-identity Pauli term is reduced to a Z-parity rotation using basis
    changes and a CNOT parity ladder. The terms must mutually commute, which is
    true within each real or imaginary factor of one fermionic excitation.
    """

    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit instance.")
    if not isinstance(operator, SparsePauliOp):
        raise TypeError("operator must be a SparsePauliOp instance.")
    if circuit.num_qubits != operator.num_qubits:
        raise ValueError(
            "Circuit and operator qubit counts must match; "
            f"got {circuit.num_qubits} and {operator.num_qubits}."
        )

    simplified = operator.simplify(atol=1.0e-12)
    _validate_commuting_hermitian_paulis(simplified)
    for pauli, coefficient in zip(
        simplified.paulis,
        simplified.coeffs,
        strict=True,
    ):
        label = pauli.to_label()
        coefficient = float(complex(coefficient).real)
        supported_qubits: list[int] = []

        for qubit, pauli_name in enumerate(reversed(label)):
            if pauli_name == "X":
                circuit.h(qubit)
                supported_qubits.append(qubit)
            elif pauli_name == "Y":
                circuit.sdg(qubit)
                circuit.h(qubit)
                supported_qubits.append(qubit)
            elif pauli_name == "Z":
                supported_qubits.append(qubit)

        if not supported_qubits:
            circuit.global_phase -= coefficient * time
            continue

        target = supported_qubits[-1]
        for control in supported_qubits[:-1]:
            circuit.cx(control, target)
        circuit.rz(2.0 * coefficient * time, target)
        for control in reversed(supported_qubits[:-1]):
            circuit.cx(control, target)

        for qubit, pauli_name in reversed(
            tuple(enumerate(reversed(label)))
        ):
            if pauli_name == "X":
                circuit.h(qubit)
            elif pauli_name == "Y":
                circuit.h(qubit)
                circuit.s(qubit)
