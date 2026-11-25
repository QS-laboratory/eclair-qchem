"""Tests for exact complex excitations in polar coordinates."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from eclair.circuits import build_polar_excitation_circuit
from eclair.excitations import Excitation
from eclair.parameter_layout import ParameterLayout

from .cases import EXCITATIONS
from .excitation_matrix_reference import exact_excitation_unitary


@pytest.mark.parametrize("excitation", EXCITATIONS)
def test_polar_circuit_matches_exact_excitation_matrix(
    excitation: Excitation,
) -> None:
    phase = 0.37
    magnitude = 0.41
    circuit = build_polar_excitation_circuit(excitation, phase, magnitude)

    actual = Operator(circuit).data
    expected = exact_excitation_unitary(
        excitation,
        magnitude * np.exp(1.0j * phase),
    )
    np.testing.assert_allclose(actual, expected, atol=1.0e-12)


def test_polar_circuit_preserves_signed_magnitude_equivalence() -> None:
    excitation = Excitation((0,), (2,), 3)
    phase = -0.28
    magnitude = -0.63
    circuit = build_polar_excitation_circuit(excitation, phase, magnitude)

    expected = exact_excitation_unitary(
        excitation,
        magnitude * np.exp(1.0j * phase),
    )
    np.testing.assert_allclose(Operator(circuit).data, expected, atol=1.0e-12)


@pytest.mark.parametrize("excitation", EXCITATIONS)
def test_zero_polar_magnitude_is_identity_for_any_phase(excitation) -> None:
    expected = np.eye(1 << (2 * excitation.num_spatial_orbitals))
    for phase in (0.0, 0.73):
        actual = Operator(build_polar_excitation_circuit(excitation, phase, 0.0)).data
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_polar_circuit_binds_parameter_layout_in_explicit_order() -> None:
    excitation = Excitation((0,), (2,), 3)
    layout = ParameterLayout((excitation,), implementation="polar")
    phase, magnitude = layout.parameters_for_excitation(excitation)
    circuit = build_polar_excitation_circuit(excitation, phase, magnitude)

    values = np.array([0.23, 0.51])
    bound = circuit.assign_parameters(layout.parameter_bindings(values))
    expected = exact_excitation_unitary(
        excitation,
        values[1] * np.exp(1.0j * values[0]),
    )

    assert circuit.metadata == {
        "implementation": "polar",
        "excitation_id": excitation.excitation_id,
        "parameter_order": ("phase", "magnitude"),
        "phase_qubit": 2,
    }
    np.testing.assert_allclose(Operator(bound).data, expected, atol=1.0e-12)


def test_polar_circuit_uses_portable_standard_gates() -> None:
    excitation = Excitation((0, 1), (2, 3), 4)
    circuit = build_polar_excitation_circuit(excitation, 0.2, 0.4)

    gate_names = {instruction.operation.name for instruction in circuit.data}
    assert gate_names <= {"h", "s", "sdg", "cx", "rz"}


def test_polar_circuit_accepts_numpy_real_scalars() -> None:
    excitation = Excitation((0,), (2,), 3)
    circuit = build_polar_excitation_circuit(
        excitation,
        np.float64(0.2),
        np.float64(0.4),
    )

    assert circuit.num_qubits == 6


@pytest.mark.parametrize(
    ("phase", "magnitude", "error_type"),
    [
        (True, 0.2, TypeError),
        (0.1 + 0.2j, 0.2, TypeError),
        (0.1, "0.2", TypeError),
        (np.inf, 0.2, ValueError),
        (0.1, np.nan, ValueError),
    ],
)
def test_polar_circuit_rejects_invalid_rotation_parameters(
    phase: object,
    magnitude: object,
    error_type: type[Exception],
) -> None:
    excitation = Excitation((0,), (2,), 3)

    with pytest.raises(error_type):
        build_polar_excitation_circuit(  # type: ignore[arg-type]
            excitation,
            phase,
            magnitude,
        )
