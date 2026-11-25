"""Hartree-Fock occupation reference in ECLAIR spin-orbital order."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

from qiskit import QuantumCircuit


@dataclass(frozen=True, slots=True)
class ReferenceState:
    """Reference circuit and its Qiskit-basis occupation metadata."""

    circuit: QuantumCircuit
    num_spatial_orbitals: int
    num_electrons: tuple[int, int]
    occupied_spin_orbitals: tuple[int, ...]
    basis_index: int
    bitstring: str


def _validated_reference_size(
    num_spatial_orbitals: int,
    num_electrons: tuple[int, int],
) -> tuple[int, tuple[int, int]]:
    if isinstance(num_spatial_orbitals, bool) or not isinstance(
        num_spatial_orbitals, Integral
    ):
        raise TypeError("num_spatial_orbitals must be a non-negative integer.")
    size = int(num_spatial_orbitals)
    if size < 0:
        raise ValueError("num_spatial_orbitals must be non-negative.")

    if not isinstance(num_electrons, tuple) or len(num_electrons) != 2:
        raise TypeError("num_electrons must be a tuple (n_alpha, n_beta).")
    validated: list[int] = []
    for name, count in zip(("n_alpha", "n_beta"), num_electrons, strict=True):
        if isinstance(count, bool) or not isinstance(count, Integral):
            raise TypeError(f"{name} must be an integer.")
        count = int(count)
        if not 0 <= count <= size:
            raise ValueError(f"{name} must be between 0 and {size}; got {count}.")
        validated.append(count)
    return size, (validated[0], validated[1])


def build_reference_state(
    num_spatial_orbitals: int,
    num_electrons: tuple[int, int],
) -> ReferenceState:
    """Prepare occupied alpha orbitals followed by occupied beta orbitals."""

    size, electrons = _validated_reference_size(
        num_spatial_orbitals,
        num_electrons,
    )
    num_alpha, num_beta = electrons
    occupied = tuple(range(num_alpha)) + tuple(
        size + index for index in range(num_beta)
    )
    circuit = QuantumCircuit(2 * size, name="reference_state")
    for qubit in occupied:
        circuit.x(qubit)

    basis_index = sum(1 << qubit for qubit in occupied)
    bitstring = format(basis_index, f"0{2 * size}b") if size else ""
    circuit.metadata = {
        "occupied_spin_orbitals": occupied,
        "basis_index": basis_index,
        "bitstring": bitstring,
    }
    return ReferenceState(
        circuit=circuit,
        num_spatial_orbitals=size,
        num_electrons=electrons,
        occupied_spin_orbitals=occupied,
        basis_index=basis_index,
        bitstring=bitstring,
    )
