from __future__ import annotations

import unittest

import numpy as np

from eclair import ElectronicStructureInput


class ElectronicStructureInputTests(unittest.TestCase):
    def make_input(self, **overrides: object) -> ElectronicStructureInput:
        defaults: dict[str, object] = {
            "one_body_integrals": np.array(
                [
                    [1.0, 0.2 + 0.1j, 0.0],
                    [0.2 - 0.1j, 2.0, 0.0],
                    [0.0, 0.0, 3.0],
                ],
                dtype=complex,
            ),
            "two_body_integrals": np.zeros((3, 3, 3, 3), dtype=complex),
            "num_electrons": (1, 1),
            "nuclear_repulsion_energy": 0.75,
            "observables": {
                "dipole_z": np.diag([0.1, 0.2, 0.3]).astype(complex),
            },
        }
        defaults.update(overrides)
        return ElectronicStructureInput(**defaults)

    def test_accepts_complex_mo_basis_integrals(self) -> None:
        data = self.make_input()

        self.assertEqual(data.num_spatial_orbitals, 3)
        self.assertEqual(data.num_electrons, (1, 1))
        self.assertEqual(data.one_body_integrals.shape, (3, 3))
        self.assertTrue(np.iscomplexobj(data.one_body_integrals))

    def test_copies_arrays_and_makes_them_read_only(self) -> None:
        one_body = np.eye(2, dtype=complex)
        two_body = np.zeros((2, 2, 2, 2), dtype=complex)
        observable = np.diag([0.1, 0.2]).astype(complex)
        data = self.make_input(
            one_body_integrals=one_body,
            two_body_integrals=two_body,
            observables={"test": observable},
        )
        one_body[0, 0] = 9.0
        two_body[0, 0, 0, 0] = 9.0
        observable[0, 0] = 9.0

        self.assertEqual(data.one_body_integrals[0, 0], 1.0)
        self.assertEqual(data.two_body_integrals[0, 0, 0, 0], 0.0)
        self.assertEqual(data.observables["test"][0, 0], 0.1)
        with self.assertRaises(ValueError):
            data.one_body_integrals[0, 0] = 2.0
        with self.assertRaises(TypeError):
            data.observables["new"] = np.eye(2)

    def test_rejects_non_square_one_body_integrals(self) -> None:
        with self.assertRaisesRegex(ValueError, "square MO-basis matrix"):
            self.make_input(
                one_body_integrals=np.zeros((2, 3)),
                two_body_integrals=np.zeros((2, 2, 2, 2)),
                observables={},
            )

    def test_rejects_batched_integrals_at_the_single_problem_api(self) -> None:
        with self.assertRaisesRegex(ValueError, "square MO-basis matrix"):
            self.make_input(
                one_body_integrals=np.zeros((19, 3, 3)),
                two_body_integrals=np.zeros((19, 3, 3, 3, 3)),
                observables={},
            )

    def test_rejects_non_hermitian_one_body_integrals(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be Hermitian"):
            self.make_input(
                one_body_integrals=np.array(
                    [
                        [1.0, 1.0, 0.0],
                        [0.0, 2.0, 0.0],
                        [0.0, 0.0, 3.0],
                    ]
                )
            )

    def test_rejects_incompatible_two_body_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "two_body_integrals must have shape"):
            self.make_input(two_body_integrals=np.zeros((2, 2, 2, 2)))

    def test_rejects_two_body_electron_exchange_symmetry_violation(self) -> None:
        integrals = np.zeros((3, 3, 3, 3), dtype=complex)
        integrals[0, 1, 0, 0] = 1.0

        with self.assertRaisesRegex(ValueError, "electron-exchange symmetry"):
            self.make_input(two_body_integrals=integrals)

    def test_rejects_two_body_hermitian_symmetry_violation(self) -> None:
        integrals = np.zeros((3, 3, 3, 3), dtype=complex)
        integrals[0, 0, 1, 1] = 1.0j

        with self.assertRaisesRegex(ValueError, "Hermitian symmetry"):
            self.make_input(two_body_integrals=integrals)

    def test_rejects_too_many_electrons_for_supplied_mos(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds the number"):
            self.make_input(num_electrons=(4, 0))

    def test_rejects_non_hermitian_observable(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be Hermitian"):
            self.make_input(
                observables={
                    "bad": np.array(
                        [
                            [0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                        ]
                    )
                }
            )

    def test_accepts_numerically_real_nuclear_energy(self) -> None:
        data = self.make_input(nuclear_repulsion_energy=1.25 + 1.0e-14j)

        self.assertEqual(data.nuclear_repulsion_energy, 1.25)


if __name__ == "__main__":
    unittest.main()
