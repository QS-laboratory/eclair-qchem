"""Tests for complete complex UCCSD ansatz assembly."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from qiskit.quantum_info import Statevector

from eclair.circuits import UCCSDAnsatz, build_uccsd_ansatz
from eclair.excitations import generate_uccsd_excitations, order_excitations

from .excitation_matrix_reference import exact_excitation_unitary


def _expected_ansatz_state(
    ansatz: UCCSDAnsatz,
    values: NDArray[np.float64],
) -> NDArray[np.complex128]:
    dimension = 1 << ansatz.num_qubits
    state = np.zeros(dimension, dtype=np.complex128)
    state[ansatz.reference_state.basis_index] = 1.0

    for excitation_index, excitation in enumerate(ansatz.excitations):
        first, second = values[2 * excitation_index : 2 * excitation_index + 2]
        if ansatz.implementation == "polar":
            unitary = exact_excitation_unitary(
                excitation,
                second * np.exp(1.0j * first),
            )
        else:
            imaginary_factor = exact_excitation_unitary(
                excitation,
                1.0j * first,
            )
            real_factor = exact_excitation_unitary(excitation, second)
            unitary = real_factor @ imaginary_factor
        state = unitary @ state
    return state


def test_ansatz_owns_reference_excitation_and_parameter_order() -> None:
    ansatz = build_uccsd_ansatz(3, (1, 1))
    expected_excitations = order_excitations(
        generate_uccsd_excitations(3, (1, 1)),
        ordering="spin_blocks",
    )

    assert ansatz.implementation == "polar"
    assert ansatz.excitation_ordering == "spin_blocks"
    assert ansatz.num_qubits == 6
    assert ansatz.excitations == expected_excitations
    assert ansatz.parameter_layout.excitations == expected_excitations
    assert ansatz.num_parameters == 2 * len(expected_excitations) == 16
    assert set(ansatz.circuit.parameters) == set(ansatz.parameter_layout.parameters)
    assert [item.operation.name for item in ansatz.circuit.data[:2]] == ["x", "x"]
    assert [
        ansatz.circuit.find_bit(item.qubits[0]).index
        for item in ansatz.circuit.data[:2]
    ] == [0, 3]

    metadata = ansatz.circuit.metadata
    assert metadata["excitation_append_order"] == tuple(
        excitation.excitation_id for excitation in expected_excitations
    )
    assert metadata["parameter_order"] == ansatz.parameter_layout.parameter_names
    assert metadata["reference_occupied_spin_orbitals"] == (0, 3)
    assert metadata["reference_basis_index"] == 0b001001
    assert metadata["reference_bitstring"] == "001001"


def test_pair_partitioned_order_is_used_for_circuit_and_parameters() -> None:
    ansatz = build_uccsd_ansatz(
        3,
        (1, 1),
        excitation_ordering="pair_partitioned",
    )
    expected = order_excitations(
        generate_uccsd_excitations(3, (1, 1)),
        ordering="pair_partitioned",
    )

    assert ansatz.excitations == expected
    assert ansatz.parameter_layout.excitations == expected
    assert [item.pair_classification for item in ansatz.excitations[:4]] == [
        "non_pair",
        "non_pair",
        "spatial_pair",
        "spatial_pair",
    ]
    assert all(item.kind == "single" for item in ansatz.excitations[4:])


@pytest.mark.parametrize(
    ("implementation", "values"),
    [
        (
            "polar",
            np.array([0.17, 0.24, -0.31, 0.19, 0.42, -0.27]),
        ),
        (
            "trotter",
            np.array([-0.13, 0.21, 0.29, -0.18, 0.16, 0.33]),
        ),
    ],
)
def test_bound_ansatz_matches_ordered_matrix_product(
    implementation: str,
    values: NDArray[np.float64],
) -> None:
    ansatz = build_uccsd_ansatz(
        2,
        (1, 1),
        implementation=implementation,  # type: ignore[arg-type]
    )

    actual = Statevector.from_instruction(ansatz.assign_parameters(values)).data
    expected = _expected_ansatz_state(ansatz, values)
    np.testing.assert_allclose(actual, expected, atol=1.0e-12)


def test_pair_partitioned_order_is_the_actual_circuit_append_order() -> None:
    ansatz = build_uccsd_ansatz(
        3,
        (1, 1),
        implementation="polar",
        excitation_ordering="pair_partitioned",
    )
    values = np.linspace(-0.35, 0.40, ansatz.num_parameters)

    actual = Statevector.from_instruction(ansatz.assign_parameters(values)).data
    expected = _expected_ansatz_state(ansatz, values)

    np.testing.assert_allclose(actual, expected, atol=1.0e-12)


def test_binding_uses_layout_for_more_than_ten_excitations() -> None:
    ansatz = build_uccsd_ansatz(4, (1, 1), implementation="trotter")
    values = np.linspace(-0.2, 0.2, ansatz.num_parameters)

    bound = ansatz.assign_parameters(values)

    assert len(ansatz.excitations) == 15
    assert ansatz.num_parameters == 30
    assert bound.num_parameters == 0
    assert ansatz.parameter_layout.parameter_names[20:22] == (
        "ucc_0010_imaginary_part",
        "ucc_0010_real_part",
    )


def test_empty_excitation_space_returns_only_the_reference() -> None:
    ansatz = build_uccsd_ansatz(2, (2, 2))

    assert ansatz.excitations == ()
    assert ansatz.num_parameters == 0
    assert ansatz.circuit.num_parameters == 0
    assert ansatz.reference_state.basis_index == 0b1111
    state = Statevector.from_instruction(ansatz.assign_parameters([])).data
    expected = np.zeros(16, dtype=complex)
    expected[0b1111] = 1.0
    np.testing.assert_allclose(state, expected)


def test_ansatz_rejects_unknown_policies_and_invalid_electron_counts() -> None:
    with pytest.raises(ValueError, match="Unsupported excitation ordering"):
        build_uccsd_ansatz(2, (1, 1), excitation_ordering="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported implementation"):
        build_uccsd_ansatz(2, (1, 1), implementation="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_alpha"):
        build_uccsd_ansatz(2, (3, 1))
