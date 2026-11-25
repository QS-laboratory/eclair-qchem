"""Tests for first-order real/imaginary excitation factorization."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from eclair.circuits import build_trotter_excitation_circuit
from eclair.excitations import Excitation
from eclair.parameter_layout import ParameterLayout

from .excitation_matrix_reference import exact_excitation_unitary
from .cases import EXCITATIONS


@pytest.mark.parametrize("excitation", EXCITATIONS)
def test_trotter_circuit_matches_first_order_product(
    excitation: Excitation,
) -> None:
    imaginary_part = -0.29
    real_part = 0.47
    circuit = build_trotter_excitation_circuit(
        excitation,
        imaginary_part,
        real_part,
    )

    imaginary_factor = exact_excitation_unitary(
        excitation,
        1.0j * imaginary_part,
    )
    real_factor = exact_excitation_unitary(excitation, real_part)
    expected = real_factor @ imaginary_factor
    np.testing.assert_allclose(Operator(circuit).data, expected, atol=1.0e-12)


def test_trotter_factor_order_is_imaginary_then_real() -> None:
    excitation = Excitation((0,), (2,), 3)
    imaginary_part = 0.31
    real_part = 0.52
    circuit = build_trotter_excitation_circuit(
        excitation,
        imaginary_part,
        real_part,
    )

    imaginary_factor = exact_excitation_unitary(
        excitation,
        1.0j * imaginary_part,
    )
    real_factor = exact_excitation_unitary(excitation, real_part)
    actual = Operator(circuit).data

    np.testing.assert_allclose(
        actual,
        real_factor @ imaginary_factor,
        atol=1.0e-12,
    )
    assert not np.allclose(actual, imaginary_factor @ real_factor)


@pytest.mark.parametrize("excitation", EXCITATIONS)
def test_zero_trotter_amplitude_is_identity(excitation) -> None:
    actual = Operator(build_trotter_excitation_circuit(excitation, 0.0, 0.0)).data
    expected = np.eye(1 << (2 * excitation.num_spatial_orbitals))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_trotter_circuit_binds_parameter_layout_in_explicit_order() -> None:
    excitation = Excitation((0, 2), (1, 3), 2)
    layout = ParameterLayout((excitation,), implementation="trotter")
    imaginary_part, real_part = layout.parameters_for_excitation(excitation)
    circuit = build_trotter_excitation_circuit(
        excitation,
        imaginary_part,
        real_part,
    )

    values = np.array([-0.17, 0.38])
    bound = circuit.assign_parameters(layout.parameter_bindings(values))
    expected = exact_excitation_unitary(
        excitation,
        values[1],
    ) @ exact_excitation_unitary(excitation, 1.0j * values[0])

    assert circuit.metadata == {
        "implementation": "trotter",
        "excitation_id": excitation.excitation_id,
        "parameter_order": ("imaginary_part", "real_part"),
        "factor_append_order": ("imaginary", "real"),
    }
    np.testing.assert_allclose(Operator(bound).data, expected, atol=1.0e-12)


@pytest.mark.parametrize(
    ("imaginary_part", "real_part", "error_type"),
    [
        (False, 0.2, TypeError),
        (0.1, 0.2j, TypeError),
        (None, 0.2, TypeError),
        (-np.inf, 0.2, ValueError),
        (0.1, np.nan, ValueError),
    ],
)
def test_trotter_circuit_rejects_invalid_rotation_parameters(
    imaginary_part: object,
    real_part: object,
    error_type: type[Exception],
) -> None:
    excitation = Excitation((0,), (2,), 3)

    with pytest.raises(error_type):
        build_trotter_excitation_circuit(  # type: ignore[arg-type]
            excitation,
            imaginary_part,
            real_part,
        )
