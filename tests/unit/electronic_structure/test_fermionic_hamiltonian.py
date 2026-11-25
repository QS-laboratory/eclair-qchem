from __future__ import annotations

import unittest

import numpy as np

from eclair.electronic_structure import (
    build_fermionic_hamiltonian,
    build_one_body_fermionic_operator,
    jordan_wigner_map,
)

from tests.reference import fermionic_matrix as _exact_fermionic_matrix


def _physicist_symmetric_integrals(
    random: np.random.Generator,
    size: int,
) -> np.ndarray:
    raw = random.normal(size=(size,) * 4) + 1.0j * random.normal(
        size=(size,) * 4
    )
    exchanged = 0.5 * (raw + raw.transpose(1, 0, 3, 2))
    return 0.5 * (exchanged + exchanged.transpose(2, 3, 0, 1).conj())


class FermionicHamiltonianTests(unittest.TestCase):
    def test_one_body_terms_use_alpha_then_beta_spin_blocks(self) -> None:
        one_body = np.array(
            [
                [1.0, 0.2j],
                [-0.2j, 2.0],
            ]
        )

        operator = build_one_body_fermionic_operator(one_body)
        terms = dict(operator.items())

        self.assertEqual(operator.register_length, 4)
        self.assertEqual(terms["+_0 -_0"], 1.0)
        self.assertEqual(terms["+_1 -_1"], 2.0)
        self.assertEqual(terms["+_2 -_2"], 1.0)
        self.assertEqual(terms["+_3 -_3"], 2.0)
        self.assertEqual(terms["+_0 -_1"], 0.2j)
        self.assertEqual(terms["+_2 -_3"], 0.2j)
        self.assertTrue(operator.is_hermitian())

    def test_single_spatial_orbital_two_body_energy(self) -> None:
        one_body = np.array([[1.25]])
        two_body = np.array([[[[0.7]]]])

        hamiltonian = build_fermionic_hamiltonian(one_body, two_body)
        qubit_hamiltonian = jordan_wigner_map(hamiltonian)

        diagonal = np.diag(qubit_hamiltonian.to_matrix())
        np.testing.assert_allclose(diagonal, [0.0, 1.25, 1.25, 3.2], atol=1.0e-12)

    def test_jordan_wigner_uses_qubit_zero_as_least_significant_bit(self) -> None:
        one_body = np.diag([2.0, 3.0])
        operator = build_one_body_fermionic_operator(one_body)

        diagonal = np.diag(jordan_wigner_map(operator).to_matrix())

        self.assertAlmostEqual(diagonal[1].real, 2.0)  # alpha orbital 0, qubit 0
        self.assertAlmostEqual(diagonal[2].real, 3.0)  # alpha orbital 1, qubit 1
        self.assertAlmostEqual(diagonal[4].real, 2.0)  # beta orbital 0, qubit 2
        self.assertAlmostEqual(diagonal[8].real, 3.0)  # beta orbital 1, qubit 3

    def test_complex_one_body_operator_maps_to_hermitian_matrix(self) -> None:
        one_body = np.array(
            [
                [0.0, 0.4 + 0.7j],
                [0.4 - 0.7j, 0.0],
            ]
        )
        two_body = np.zeros((2, 2, 2, 2), dtype=complex)

        matrix = jordan_wigner_map(
            build_fermionic_hamiltonian(one_body, two_body)
        ).to_matrix()

        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1.0e-12)

    def test_two_body_index_order_matches_independent_fock_space_action(self) -> None:
        random = np.random.default_rng(617)
        raw_one_body = random.normal(size=(2, 2)) + 1.0j * random.normal(
            size=(2, 2)
        )
        one_body = 0.5 * (raw_one_body + raw_one_body.conj().T)
        two_body = _physicist_symmetric_integrals(random, 2)

        mapped_matrix = jordan_wigner_map(
            build_fermionic_hamiltonian(
                one_body,
                two_body,
                coefficient_threshold=0.0,
            ),
            coefficient_threshold=0.0,
        ).to_matrix()

        np.testing.assert_allclose(
            mapped_matrix,
            _exact_fermionic_matrix(one_body, two_body),
            atol=1.0e-11,
        )

    def test_rejects_chemist_like_two_body_axis_symmetry(self) -> None:
        two_body = np.zeros((2, 2, 2, 2), dtype=complex)
        two_body[0, 1, 0, 0] = 1.0

        with self.assertRaisesRegex(ValueError, r"g\[p,q,r,s\]"):
            build_fermionic_hamiltonian(np.eye(2), two_body)


if __name__ == "__main__":
    unittest.main()
