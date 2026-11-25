"""Tests for the active-space occupation reference circuit."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from eclair.circuits import build_reference_state


def test_reference_state_uses_alpha_then_beta_spin_orbitals() -> None:
    reference = build_reference_state(3, (2, 1))

    assert reference.num_spatial_orbitals == 3
    assert reference.num_electrons == (2, 1)
    assert reference.occupied_spin_orbitals == (0, 1, 3)
    assert reference.basis_index == 0b001011
    assert reference.bitstring == "001011"
    assert reference.circuit.metadata == {
        "occupied_spin_orbitals": (0, 1, 3),
        "basis_index": 0b001011,
        "bitstring": "001011",
    }

    statevector = Statevector.from_instruction(reference.circuit).data
    expected = np.zeros(1 << 6, dtype=complex)
    expected[0b001011] = 1.0
    np.testing.assert_allclose(statevector, expected)


def test_reference_state_supports_open_shell_and_empty_sectors() -> None:
    open_shell = build_reference_state(2, (1, 0))
    assert open_shell.occupied_spin_orbitals == (0,)
    assert open_shell.bitstring == "0001"

    empty = build_reference_state(0, (0, 0))
    assert empty.circuit.num_qubits == 0
    assert empty.occupied_spin_orbitals == ()
    assert empty.basis_index == 0
    assert empty.bitstring == ""


@pytest.mark.parametrize(
    ("num_spatial_orbitals", "num_electrons", "error_type"),
    [
        (True, (0, 0), TypeError),
        (-1, (0, 0), ValueError),
        (2, [1, 1], TypeError),
        (2, (1,), TypeError),
        (2, (True, 0), TypeError),
        (2, (-1, 0), ValueError),
        (2, (3, 0), ValueError),
    ],
)
def test_reference_state_rejects_invalid_sizes(
    num_spatial_orbitals: object,
    num_electrons: object,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        build_reference_state(num_spatial_orbitals, num_electrons)  # type: ignore[arg-type]
