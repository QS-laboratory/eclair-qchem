"""Assembly of the complete parameterized complex UCCSD ansatz."""

from __future__ import annotations

from dataclasses import dataclass

from numpy.typing import ArrayLike
from qiskit import QuantumCircuit

from ..excitations import (
    Excitation,
    ExcitationOrdering,
    generate_uccsd_excitations,
    order_excitations,
)
from ..parameter_layout import ParameterImplementation, ParameterLayout
from .polar_excitation import build_polar_excitation_circuit
from .reference_state import ReferenceState, build_reference_state
from .trotter_excitation import build_trotter_excitation_circuit


@dataclass(frozen=True, slots=True)
class UCCSDAnsatz:
    """A parameterized circuit and its authoritative parameter metadata."""

    circuit: QuantumCircuit
    reference_state: ReferenceState
    excitations: tuple[Excitation, ...]
    parameter_layout: ParameterLayout
    implementation: ParameterImplementation
    excitation_ordering: ExcitationOrdering

    @property
    def num_qubits(self) -> int:
        """Number of active spin-orbital qubits."""

        return self.circuit.num_qubits

    @property
    def num_parameters(self) -> int:
        """Length of the numerical parameter vector."""

        return self.parameter_layout.num_parameters

    def assign_parameters(self, values: ArrayLike) -> QuantumCircuit:
        """Return a bound copy using the explicit numerical vector order."""

        return self.circuit.assign_parameters(
            self.parameter_layout.parameter_bindings(values),
            inplace=False,
        )


def build_uccsd_ansatz(
    num_spatial_orbitals: int,
    num_electrons: tuple[int, int],
    *,
    implementation: ParameterImplementation = "polar",
    excitation_ordering: ExcitationOrdering = "spin_blocks",
) -> UCCSDAnsatz:
    """Build the occupation reference followed by every ordered excitation.

    Excitation circuits are appended in :attr:`UCCSDAnsatz.excitations` order.
    Consequently, if that sequence is ``(E_1, ..., E_M)``, the state is
    ``U_M ... U_1 |reference>``.
    """

    reference_state = build_reference_state(
        num_spatial_orbitals,
        num_electrons,
    )
    excitations = order_excitations(
        generate_uccsd_excitations(num_spatial_orbitals, num_electrons),
        ordering=excitation_ordering,
    )
    parameter_layout = ParameterLayout(
        excitations,
        implementation=implementation,
    )

    circuit = reference_state.circuit.copy(name="complex_uccsd")
    for excitation in excitations:
        first_parameter, second_parameter = (
            parameter_layout.parameters_for_excitation(excitation)
        )
        if implementation == "polar":
            excitation_circuit = build_polar_excitation_circuit(
                excitation,
                phase=first_parameter,
                magnitude=second_parameter,
            )
        else:
            excitation_circuit = build_trotter_excitation_circuit(
                excitation,
                imaginary_part=first_parameter,
                real_part=second_parameter,
            )
        circuit.compose(
            excitation_circuit,
            qubits=range(circuit.num_qubits),
            inplace=True,
        )

    circuit.metadata = {
        "implementation": implementation,
        "excitation_ordering": excitation_ordering,
        "excitation_append_order": tuple(
            excitation.excitation_id for excitation in excitations
        ),
        "parameter_order": parameter_layout.parameter_names,
        "reference_occupied_spin_orbitals": (
            reference_state.occupied_spin_orbitals
        ),
        "reference_basis_index": reference_state.basis_index,
        "reference_bitstring": reference_state.bitstring,
    }
    return UCCSDAnsatz(
        circuit=circuit,
        reference_state=reference_state,
        excitations=excitations,
        parameter_layout=parameter_layout,
        implementation=implementation,
        excitation_ordering=excitation_ordering,
    )
