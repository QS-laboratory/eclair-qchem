from __future__ import annotations

import unittest

from eclair.excitations import (
    Excitation,
    generate_uccsd_excitations,
    order_excitations,
)


class ExcitationOrderingTests(unittest.TestCase):
    def test_spin_blocks_have_the_documented_order(self) -> None:
        generated = generate_uccsd_excitations(5, (2, 2))
        ordered = order_excitations(reversed(generated), ordering="spin_blocks")
        block_order = {
            ("double", "alpha_beta"): 0,
            ("double", "alpha_alpha"): 1,
            ("double", "beta_beta"): 2,
            ("single", "alpha"): 3,
            ("single", "beta"): 4,
        }
        blocks = [
            block_order[(item.kind, item.spin_classification)] for item in ordered
        ]
        expected = tuple(
            item
            for block in block_order
            for item in generated
            if (item.kind, item.spin_classification) == block
        )

        self.assertEqual(blocks, sorted(blocks))
        self.assertEqual(ordered, expected)

    def test_pair_partitioned_exact_order_for_two_electron_example(self) -> None:
        generated = generate_uccsd_excitations(3, (1, 1))
        ordered = order_excitations(generated, ordering="pair_partitioned")

        expected = (
            Excitation((0, 3), (1, 5), 3),
            Excitation((0, 3), (2, 4), 3),
            Excitation((0, 3), (1, 4), 3),
            Excitation((0, 3), (2, 5), 3),
            Excitation((0,), (1,), 3),
            Excitation((0,), (2,), 3),
            Excitation((3,), (4,), 3),
            Excitation((3,), (5,), 3),
        )
        self.assertEqual(ordered, expected)
        self.assertEqual(
            [item.pair_classification for item in ordered[:4]],
            ["non_pair", "non_pair", "spatial_pair", "spatial_pair"],
        )

    def test_orderings_preserve_same_individual_spin_orbital_set(self) -> None:
        generated = generate_uccsd_excitations(5, (2, 2))
        spin_blocks = order_excitations(generated, ordering="spin_blocks")
        pair_partitioned = order_excitations(
            generated,
            ordering="pair_partitioned",
        )

        self.assertEqual(set(spin_blocks), set(pair_partitioned))
        self.assertEqual(len(spin_blocks), len(pair_partitioned))
        self.assertEqual(
            {item.excitation_id for item in spin_blocks},
            {item.excitation_id for item in pair_partitioned},
        )

    def test_pair_ordering_is_independent_of_input_order(self) -> None:
        generated = generate_uccsd_excitations(4, (2, 1))

        forward = order_excitations(generated, ordering="pair_partitioned")
        backward = order_excitations(
            reversed(generated),
            ordering="pair_partitioned",
        )

        self.assertEqual(forward, backward)

    def test_rejects_duplicate_excitations(self) -> None:
        excitation = Excitation((0,), (1,), 2)

        with self.assertRaisesRegex(ValueError, "duplicates"):
            order_excitations(
                [excitation, excitation],
                ordering="spin_blocks",
            )

    def test_rejects_unknown_ordering(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            order_excitations([], ordering="unknown")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
