from __future__ import annotations

import unittest

from eclair.excitations import Excitation


class ExcitationTests(unittest.TestCase):
    def test_opposite_spin_double_metadata_fixes_operator_convention(self) -> None:
        excitation = Excitation(
            occupied=(0, 4),
            virtual=(2, 6),
            num_spatial_orbitals=4,
        )

        self.assertEqual(excitation.rank, 2)
        self.assertEqual(excitation.kind, "double")
        self.assertEqual(excitation.spin_classification, "alpha_beta")
        self.assertEqual(excitation.pair_classification, "spatial_pair")
        self.assertEqual(excitation.spatial_pairs, ((2, 0), (2, 0)))
        self.assertEqual(excitation.creation_indices, (2, 6))
        self.assertEqual(excitation.annihilation_indices, (4, 0))
        self.assertEqual(excitation.fermionic_label, "+_2 +_6 -_4 -_0")
        self.assertEqual(
            excitation.excitation_id,
            "double_alpha_beta__occ_0_4__vir_2_6",
        )

    def test_spatial_pair_classification_uses_spatial_indices_only(self) -> None:
        pair = Excitation((0, 4), (2, 6), 4)
        non_pair = Excitation((0, 4), (2, 7), 4)

        self.assertEqual(pair.pair_classification, "spatial_pair")
        self.assertEqual(non_pair.pair_classification, "non_pair")

    def test_single_has_no_pair_classification(self) -> None:
        excitation = Excitation((4,), (7,), 4)

        self.assertEqual(excitation.kind, "single")
        self.assertEqual(excitation.spin_classification, "beta")
        self.assertIsNone(excitation.pair_classification)
        self.assertEqual(excitation.fermionic_label, "+_7 -_4")

    def test_rejects_noncanonical_same_spin_double(self) -> None:
        with self.assertRaisesRegex(ValueError, "ascending order"):
            Excitation((1, 0), (2, 3), 4)

    def test_rejects_beta_alpha_double_order(self) -> None:
        with self.assertRaisesRegex(ValueError, "alpha before beta"):
            Excitation((4, 0), (6, 2), 4)

    def test_rejects_spin_changing_excitation(self) -> None:
        with self.assertRaisesRegex(ValueError, "conserve spin"):
            Excitation((0,), (4,), 4)

    def test_is_hashable_for_excitation_set_comparisons(self) -> None:
        excitation = Excitation((0,), (2,), 4)

        self.assertEqual({excitation, excitation}, {excitation})


if __name__ == "__main__":
    unittest.main()
