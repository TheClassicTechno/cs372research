import unittest

import audit as a
import numpy as np


class Audit(unittest.TestCase):
    def test_tie(self):
        np.testing.assert_allclose(a.weights([1, 1, 0]), [0.5, 0.5, 0])
        with self.assertRaises(ValueError):
            a.weights([1, np.nan])

    def test_calendar(self):
        self.assertEqual(
            a.blocks(["2023Q1", "2023Q2", "2023Q4", "2025Q1"], 2),
            ["2023-0", "2023-0", "2023-1", "2025-0"],
        )

    def test_weighting(self):
        self.assertEqual(
            a.sensitivity(np.array([[0], [0], [3]]), ["a", "a", "b"])["omit"],
            {"a": [3.0], "b": [0.0]},
        )

    def test_replay(self):
        self.assertEqual(a.run()["quarter"]["blocks"], 12)
