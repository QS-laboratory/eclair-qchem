"""First-order real/imaginary factorization of complex excitations."""

from __future__ import annotations

from qiskit import QuantumCircuit

from ..excitations import Excitation
from .excitation_primitives import (
    RotationTime,
    append_commuting_pauli_evolution,
    build_excitation_evolution_operators,
    validated_rotation_time,
)


def build_trotter_excitation_circuit(
    excitation: Excitation,
    imaginary_part: RotationTime,
    real_part: RotationTime,
) -> QuantumCircuit:
    r"""Build the supported first-order complex excitation product.

    The imaginary factor is appended first, then the real factor. Therefore the
    circuit acts as

    ``exp(real_part*(A-A_dagger)) @ exp(i*imaginary_part*(A+A_dagger))``.
    """

    if not isinstance(excitation, Excitation):
        raise TypeError("excitation must be an Excitation instance.")
    imaginary_part = validated_rotation_time(
        imaginary_part,
        name="imaginary_part",
    )
    real_part = validated_rotation_time(real_part, name="real_part")

    num_qubits = 2 * excitation.num_spatial_orbitals
    circuit = QuantumCircuit(num_qubits, name="trotter_excitation")
    operators = build_excitation_evolution_operators(excitation)
    append_commuting_pauli_evolution(
        circuit,
        operators.imaginary_part_hamiltonian,
        imaginary_part,
    )
    append_commuting_pauli_evolution(
        circuit,
        operators.real_part_hamiltonian,
        real_part,
    )
    circuit.metadata = {
        "implementation": "trotter",
        "excitation_id": excitation.excitation_id,
        "parameter_order": ("imaginary_part", "real_part"),
        "factor_append_order": ("imaginary", "real"),
    }
    return circuit
