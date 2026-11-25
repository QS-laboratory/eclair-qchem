from __future__ import annotations

import unittest

import numpy as np

from eclair import ElectronicStructureInput, ElectronicStructureProblem


class ElectronicStructureProblemTests(unittest.TestCase):
    def make_problem(self) -> ElectronicStructureProblem:
        one_body = np.diag([-1.0, 0.5])
        two_body = np.zeros((2, 2, 2, 2))
        two_body[0, 0, 0, 0] = 0.6
        two_body[1, 1, 1, 1] = 0.2
        data = ElectronicStructureInput(
            one_body_integrals=one_body,
            two_body_integrals=two_body,
            num_electrons=(1, 1),
            nuclear_repulsion_energy=2.0,
            observables={"weighted_number": np.diag([3.0, 4.0])},
        )
        return ElectronicStructureProblem(data, frozen_core_orbitals=[0])

    def test_problem_connects_input_to_cached_qubit_operators(self) -> None:
        problem = self.make_problem()

        self.assertEqual(problem.active_space.num_electrons, (0, 0))
        self.assertEqual(problem.hamiltonian.num_electrons, (0, 0))
        self.assertEqual(problem.hamiltonian.num_spatial_orbitals, 1)
        self.assertEqual(problem.hamiltonian.active_orbitals, (1,))
        self.assertAlmostEqual(problem.hamiltonian.energy_offset, 0.6)
        self.assertEqual(problem.hamiltonian.qubit_hamiltonian.num_qubits, 2)

        diagonal = np.diag(problem.hamiltonian.qubit_hamiltonian.to_matrix())
        np.testing.assert_allclose(diagonal, [0.0, 0.5, 0.5, 1.2], atol=1.0e-12)

    def test_observable_uses_same_qubit_layout_and_separate_offset(self) -> None:
        problem = self.make_problem()

        observable = problem.observables["weighted_number"]
        self.assertEqual(observable.name, "weighted_number")
        self.assertEqual(observable.core_offset, 6.0)
        self.assertEqual(observable.qubit_operator.num_qubits, 2)
        np.testing.assert_allclose(
            np.diag(observable.qubit_operator.to_matrix()),
            [0.0, 4.0, 4.0, 8.0],
            atol=1.0e-12,
        )
        with self.assertRaises(TypeError):
            problem.observables["new"] = observable

    def test_problem_exposes_original_and_active_index_metadata(self) -> None:
        problem = self.make_problem()

        self.assertEqual(problem.active_space.active_orbitals, (1,))
        self.assertEqual(dict(problem.active_space.mo_to_active_index), {1: 0})
        self.assertEqual(problem.active_space.original_mo_index(0), 1)


if __name__ == "__main__":
    unittest.main()
