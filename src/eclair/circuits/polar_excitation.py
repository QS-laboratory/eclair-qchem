"""Exact complex excitation circuits in polar coordinates."""

from __future__ import annotations

from qiskit import QuantumCircuit

from ..excitations import Excitation
from .excitation_primitives import (
    RotationTime,
    append_commuting_pauli_evolution,
    build_excitation_evolution_operators,
    validated_rotation_time,
)


def build_polar_excitation_circuit(
    excitation: Excitation,
    phase: RotationTime,
    magnitude: RotationTime,
) -> QuantumCircuit:
    r"""Build ``exp(tau*A - tau.conj()*A_dagger)`` exactly.

    ``tau = magnitude * exp(i*phase)``. The circuit conjugates the real
    excitation by an orbital phase on one virtual spin orbital, so this remains
    exact for single, opposite-spin double, and same-spin double excitations.
    """

    if not isinstance(excitation, Excitation):
        raise TypeError("excitation must be an Excitation instance.")
    phase = validated_rotation_time(phase, name="phase")
    magnitude = validated_rotation_time(magnitude, name="magnitude")

    num_qubits = 2 * excitation.num_spatial_orbitals
    circuit = QuantumCircuit(num_qubits, name="polar_excitation")
    phase_qubit = excitation.virtual[-1]
    operators = build_excitation_evolution_operators(excitation)

    circuit.rz(-phase, phase_qubit)
    append_commuting_pauli_evolution(
        circuit,
        operators.real_part_hamiltonian,
        magnitude,
    )
    circuit.rz(phase, phase_qubit)
    circuit.metadata = {
        "implementation": "polar",
        "excitation_id": excitation.excitation_id,
        "parameter_order": ("phase", "magnitude"),
        "phase_qubit": phase_qubit,
    }
    return circuit
