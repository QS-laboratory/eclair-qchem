from __future__ import annotations

import math
import unittest

from eclair.excitations import generate_uccsd_excitations


class ExcitationGenerationTests(unittest.TestCase):
    def test_two_electron_four_orbital_set_matches_reference_code(self) -> None:
        excitations = generate_uccsd_excitations(4, (1, 1))
        generated = {(item.occupied, item.virtual) for item in excitations}
        expected_singles = {
            ((0,), (1,)),
            ((0,), (2,)),
            ((0,), (3,)),
            ((4,), (5,)),
            ((4,), (6,)),
            ((4,), (7,)),
        }
        expected_doubles = {
            ((0, 4), (alpha_virtual, beta_virtual))
            for alpha_virtual in (1, 2, 3)
            for beta_virtual in (5, 6, 7)
        }

        self.assertEqual(generated, expected_singles | expected_doubles)
        self.assertEqual(len(excitations), 15)

    def test_four_electron_five_orbital_counts_match_reference_code(self) -> None:
        excitations = generate_uccsd_excitations(5, (2, 2))
        block_counts: dict[tuple[str, str], int] = {}
        for excitation in excitations:
            key = (excitation.kind, excitation.spin_classification)
            block_counts[key] = block_counts.get(key, 0) + 1

        self.assertEqual(block_counts[("single", "alpha")], 6)
        self.assertEqual(block_counts[("single", "beta")], 6)
        self.assertEqual(block_counts[("double", "alpha_alpha")], 3)
        self.assertEqual(block_counts[("double", "alpha_beta")], 36)
        self.assertEqual(block_counts[("double", "beta_beta")], 3)
        self.assertEqual(len(excitations), 54)
        self.assertEqual(len({item.excitation_id for item in excitations}), 54)

    def test_open_shell_excitation_count_matches_combinatorics(self) -> None:
        num_spatial_orbitals = 4
        num_alpha, num_beta = 2, 1
        excitations = generate_uccsd_excitations(
            num_spatial_orbitals,
            (num_alpha, num_beta),
        )

        num_virtual_alpha = num_spatial_orbitals - num_alpha
        num_virtual_beta = num_spatial_orbitals - num_beta
        expected = (
            num_alpha * num_virtual_alpha
            + num_beta * num_virtual_beta
            + math.comb(num_alpha, 2) * math.comb(num_virtual_alpha, 2)
            + num_alpha * num_beta * num_virtual_alpha * num_virtual_beta
            + math.comb(num_beta, 2) * math.comb(num_virtual_beta, 2)
        )
        self.assertEqual(len(excitations), expected)
        self.assertEqual(expected, 20)

    def test_empty_excitation_space_is_valid(self) -> None:
        self.assertEqual(generate_uccsd_excitations(2, (2, 2)), ())
        self.assertEqual(generate_uccsd_excitations(2, (0, 0)), ())

    def test_rejects_invalid_electron_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "n_alpha"):
            generate_uccsd_excitations(3, (4, 1))


if __name__ == "__main__":
    unittest.main()
