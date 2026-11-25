from __future__ import annotations

import unittest
from collections.abc import Mapping

import numpy as np

from eclair.electronic_structure import ElectronicStructureInput, reduce_active_space


def _physicist_symmetric_integrals(
    random: np.random.Generator,
    size: int,
) -> np.ndarray:
    raw = random.normal(size=(size,) * 4) + 1.0j * random.normal(
        size=(size,) * 4
    )
    exchanged = 0.5 * (raw + raw.transpose(1, 0, 3, 2))
    return 0.5 * (exchanged + exchanged.transpose(2, 3, 0, 1).conj())


class ActiveSpaceTests(unittest.TestCase):
    def setUp(self) -> None:
        random = np.random.default_rng(321)
        raw_one_body = random.normal(size=(4, 4)) + 1.0j * random.normal(
            size=(4, 4)
        )
        self.one_body = 0.5 * (raw_one_body + raw_one_body.conj().T)
        self.two_body = _physicist_symmetric_integrals(random, 4)
        raw_observable = random.normal(size=(4, 4)) + 1.0j * random.normal(
            size=(4, 4)
        )
        self.observable = 0.5 * (raw_observable + raw_observable.conj().T)

    def make_input(
        self,
        *,
        num_electrons: tuple[int, int],
        nuclear_repulsion_energy: float,
        one_body_integrals: np.ndarray | None = None,
        two_body_integrals: np.ndarray | None = None,
        observables: Mapping[str, np.ndarray] | None = None,
    ) -> ElectronicStructureInput:
        return ElectronicStructureInput(
            one_body_integrals=(
                self.one_body
                if one_body_integrals is None
                else one_body_integrals
            ),
            two_body_integrals=(
                self.two_body
                if two_body_integrals is None
                else two_body_integrals
            ),
            num_electrons=num_electrons,
            nuclear_repulsion_energy=nuclear_repulsion_energy,
            observables=(
                {"test_observable": self.observable}
                if observables is None
                else observables
            ),
        )

    def test_noncontiguous_frozen_core_matches_explicit_formula(self) -> None:
        frozen = (2, 0)
        reduced = reduce_active_space(
            self.make_input(
                num_electrons=(3, 3),
                nuclear_repulsion_energy=1.25,
            ),
            frozen_core_orbitals=frozen,
        )

        expected_effective = self.one_body.copy()
        expected_core_energy = 0.0j
        for i in frozen:
            expected_effective += (
                2.0 * self.two_body[:, i, :, i]
                - self.two_body[:, i, i, :]
            )
            expected_core_energy += 2.0 * self.one_body[i, i]
            for j in frozen:
                expected_core_energy += (
                    2.0 * self.two_body[i, j, i, j]
                    - self.two_body[i, j, j, i]
                )

        active = (1, 3)
        np.testing.assert_allclose(
            reduced.one_body_integrals,
            expected_effective[np.ix_(active, active)],
        )
        np.testing.assert_allclose(
            reduced.two_body_integrals,
            self.two_body[np.ix_(active, active, active, active)],
        )
        self.assertAlmostEqual(reduced.frozen_core_energy, expected_core_energy.real)
        self.assertAlmostEqual(
            reduced.energy_offset,
            1.25 + expected_core_energy.real,
        )
        self.assertEqual(reduced.num_electrons, (1, 1))
        self.assertEqual(reduced.frozen_core_orbitals, (0, 2))
        self.assertEqual(reduced.active_orbitals, active)
        self.assertEqual(dict(reduced.mo_to_active_index), {1: 0, 3: 1})
        self.assertEqual(reduced.original_mo_index(1), 3)

    def test_observable_has_separate_core_offset(self) -> None:
        reduced = reduce_active_space(
            self.make_input(
                num_electrons=(2, 2),
                nuclear_repulsion_energy=8.0,
            ),
            frozen_core_orbitals=[1],
        )

        observable = reduced.observables["test_observable"]
        active = (0, 2, 3)
        np.testing.assert_allclose(
            observable.one_body_integrals,
            self.observable[np.ix_(active, active)],
        )
        self.assertAlmostEqual(observable.core_offset, 2.0 * self.observable[1, 1].real)
        self.assertNotEqual(observable.core_offset, reduced.energy_offset)

    def test_no_frozen_core_retains_all_orbitals(self) -> None:
        reduced = reduce_active_space(
            self.make_input(
                num_electrons=(2, 1),
                nuclear_repulsion_energy=0.75,
            )
        )

        np.testing.assert_allclose(reduced.one_body_integrals, self.one_body)
        np.testing.assert_allclose(reduced.two_body_integrals, self.two_body)
        self.assertEqual(reduced.num_electrons, (2, 1))
        self.assertEqual(reduced.active_orbitals, (0, 1, 2, 3))
        self.assertEqual(reduced.frozen_core_energy, 0.0)
        self.assertEqual(reduced.energy_offset, 0.75)
        self.assertFalse(reduced.one_body_integrals.flags.writeable)
        self.assertFalse(reduced.two_body_integrals.flags.writeable)

    def test_complex_two_body_terms_promote_real_one_body_dtype(self) -> None:
        one_body = np.diag([1.0, 2.0])
        two_body = np.zeros((2, 2, 2, 2), dtype=complex)
        two_body[1, 0, 1, 0] = 0.4
        two_body[0, 1, 0, 1] = 0.4
        data = self.make_input(
            one_body_integrals=one_body,
            two_body_integrals=two_body,
            num_electrons=(1, 1),
            nuclear_repulsion_energy=0.0,
            observables={},
        )

        reduced = reduce_active_space(data, frozen_core_orbitals=[0])

        self.assertTrue(np.iscomplexobj(reduced.one_body_integrals))
        np.testing.assert_allclose(reduced.one_body_integrals, [[2.8]])

    def test_rejects_duplicate_frozen_core_indices(self) -> None:
        data = self.make_input(
            num_electrons=(3, 3),
            nuclear_repulsion_energy=0.0,
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reduce_active_space(data, frozen_core_orbitals=[0, 0])

    def test_rejects_frozen_orbital_not_doubly_occupied(self) -> None:
        data = self.make_input(
            num_electrons=(3, 2),
            nuclear_repulsion_energy=0.0,
        )
        with self.assertRaisesRegex(ValueError, "doubly occupied"):
            reduce_active_space(data, frozen_core_orbitals=[2])

    def test_rejects_out_of_range_frozen_core_index(self) -> None:
        data = self.make_input(
            num_electrons=(3, 3),
            nuclear_repulsion_energy=0.0,
        )
        with self.assertRaisesRegex(ValueError, "MO range"):
            reduce_active_space(data, frozen_core_orbitals=[4])


if __name__ == "__main__":
    unittest.main()
