from __future__ import annotations

import unittest

import numpy as np
from qiskit import QuantumCircuit

from eclair.excitations import Excitation, generate_uccsd_excitations
from eclair.parameter_layout import ParameterLayout


class ParameterLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.excitations = generate_uccsd_excitations(3, (1, 1))

    def test_polar_sequence_and_metadata_are_explicit(self) -> None:
        layout = ParameterLayout(self.excitations[:2], implementation="polar")

        self.assertEqual(layout.num_excitations, 2)
        self.assertEqual(layout.num_parameters, 4)
        self.assertEqual(
            layout.parameter_names,
            (
                "ucc_0000_phase",
                "ucc_0000_magnitude",
                "ucc_0001_phase",
                "ucc_0001_magnitude",
            ),
        )
        self.assertEqual(
            tuple(item.semantic for item in layout.metadata),
            ("phase", "magnitude", "phase", "magnitude"),
        )
        self.assertEqual(
            tuple(item.vector_index for item in layout.metadata),
            (0, 1, 2, 3),
        )
        self.assertEqual(
            layout.metadata[0].excitation_id,
            self.excitations[0].excitation_id,
        )
        self.assertEqual(layout.metadata[0].occupied, self.excitations[0].occupied)
        self.assertEqual(layout.metadata[0].virtual, self.excitations[0].virtual)

    def test_trotter_sequence_is_imaginary_then_real(self) -> None:
        layout = ParameterLayout(self.excitations[:1], implementation="trotter")

        self.assertEqual(
            layout.parameter_names,
            ("ucc_0000_imaginary_part", "ucc_0000_real_part"),
        )
        self.assertEqual(
            tuple(item.semantic for item in layout.metadata),
            ("imaginary_part", "real_part"),
        )
        np.testing.assert_allclose(
            layout.complex_amplitudes([0.4, -0.7]),
            [-0.7 + 0.4j],
        )

    def test_excitation_slice_and_parameter_lookup(self) -> None:
        layout = ParameterLayout(self.excitations[:2])
        second = self.excitations[1]

        self.assertEqual(layout.parameter_slice(second), slice(2, 4))
        self.assertEqual(
            layout.parameter_slice(second.excitation_id),
            slice(2, 4),
        )
        self.assertEqual(
            layout.parameters_for_excitation(second),
            layout.parameters[2:4],
        )
        with self.assertRaises(TypeError):
            layout.excitation_slices["new"] = slice(0, 2)

    def test_bindings_follow_layout_not_circuit_parameter_sorting(self) -> None:
        layout = ParameterLayout(self.excitations[:1], implementation="polar")
        circuit = QuantumCircuit(1)
        phase, magnitude = layout.parameters
        circuit.rz(phase, 0)
        circuit.rx(magnitude, 0)

        bindings = layout.parameter_bindings([0.25, 0.75])
        bound = circuit.assign_parameters(bindings)

        self.assertEqual(bindings[phase], 0.25)
        self.assertEqual(bindings[magnitude], 0.75)
        self.assertEqual(bound.num_parameters, 0)

    def test_more_than_ten_excitations_keep_numeric_vector_order(self) -> None:
        excitations = generate_uccsd_excitations(4, (1, 1))
        layout = ParameterLayout(excitations, implementation="polar")
        values = np.arange(layout.num_parameters, dtype=float)
        bindings = layout.parameter_bindings(values)

        self.assertGreater(layout.num_excitations, 10)
        self.assertEqual(layout.metadata[20].excitation_index, 10)
        self.assertEqual(layout.metadata[20].semantic, "phase")
        self.assertEqual(bindings[layout.parameters[20]], 20.0)
        self.assertEqual(bindings[layout.parameters[21]], 21.0)

    def test_negative_magnitude_canonicalization_preserves_amplitude(
        self,
    ) -> None:
        layout = ParameterLayout(self.excitations[:2], implementation="polar")
        working = np.array([-0.3, -1.2, 7.2, 2.3])

        canonical = layout.canonicalize(working)

        self.assertGreaterEqual(canonical[1], 0.0)
        self.assertGreaterEqual(canonical[3], 0.0)
        self.assertTrue(np.all(canonical[0::2] >= 0.0))
        self.assertTrue(np.all(canonical[0::2] < 2.0 * np.pi))
        np.testing.assert_allclose(
            layout.complex_amplitudes(canonical),
            layout.complex_amplitudes(working),
            atol=1.0e-12,
        )
        for excitation_index in range(2):
            start = 2 * excitation_index
            phase, signed_magnitude = working[start : start + 2]
            canonical_phase, magnitude = canonical[start : start + 2]
            expected_action = np.array(
                [
                    np.cos(signed_magnitude),
                    np.exp(1.0j * phase) * np.sin(signed_magnitude),
                ]
            )
            canonical_action = np.array(
                [
                    np.cos(magnitude),
                    np.exp(1.0j * canonical_phase) * np.sin(magnitude),
                ]
            )
            np.testing.assert_allclose(canonical_action, expected_action)
        self.assertFalse(canonical.flags.writeable)

    def test_zero_magnitude_has_reproducible_zero_phase(self) -> None:
        layout = ParameterLayout(self.excitations[:1], implementation="polar")

        canonical = layout.canonicalize([5.7, -1.0e-14])

        np.testing.assert_array_equal(canonical, [0.0, 0.0])

    def test_trotter_canonicalization_does_not_change_signed_components(self) -> None:
        layout = ParameterLayout(self.excitations[:1], implementation="trotter")

        canonical = layout.canonicalize([-4.0, -2.0])

        np.testing.assert_array_equal(canonical, [-4.0, -2.0])
        self.assertFalse(canonical.flags.writeable)

    def test_empty_layout_is_supported(self) -> None:
        layout = ParameterLayout((), implementation="polar")

        self.assertEqual(layout.num_excitations, 0)
        self.assertEqual(layout.num_parameters, 0)
        np.testing.assert_array_equal(layout.canonicalize([]), [])
        np.testing.assert_array_equal(layout.complex_amplitudes([]), [])

    def test_rejects_mixed_system_sizes_and_duplicate_excitations(self) -> None:
        first = Excitation((0,), (1,), 2)
        different_size = Excitation((0,), (1,), 3)

        with self.assertRaisesRegex(ValueError, "same number"):
            ParameterLayout([first, different_size])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            ParameterLayout([first, first])

    def test_rejects_invalid_vectors_and_implementation(self) -> None:
        layout = ParameterLayout(self.excitations[:1])

        with self.assertRaisesRegex(ValueError, "Expected 2"):
            layout.validate_vector([0.0])
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            layout.validate_vector([[0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "finite"):
            layout.validate_vector([0.0, np.inf])
        with self.assertRaisesRegex(TypeError, "real numeric"):
            layout.validate_vector([0.0j, 1.0j])
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            ParameterLayout([], implementation="other")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
