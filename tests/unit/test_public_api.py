from __future__ import annotations

import unittest

import eclair


class PublicApiTests(unittest.TestCase):
    def test_initial_public_symbols_are_importable(self) -> None:
        expected = {
            "ComplexUCCSDVQE",
            "ElectronicStructureInput",
            "ElectronicStructureProblem",
            "SavedVQEResult",
            "VQEResult",
            "load_vqe_result",
            "save_vqe_result",
        }

        self.assertEqual(set(eclair.__all__), expected)
        for name in expected:
            self.assertTrue(hasattr(eclair, name))


if __name__ == "__main__":
    unittest.main()
