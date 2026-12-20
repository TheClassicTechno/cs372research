import unittest
from trigger_review import summarize, turnover


class TriggerReview(unittest.TestCase):
    def test_distance(self):
        self.assertAlmostEqual(turnover({"A": 1}, {"A": .95, "_CASH_": .05}), .05)
        self.assertEqual(turnover({"A": 1}, {"B": 1}), 1)

    def test_separate_unexposed(self):
        rows = {"a": ("2023Q1", True, 1, 0), "b": ("2023Q2", False, 0, .2)}
        report = summarize(rows)
        self.assertEqual(report["False"]["changed"], 1)
        self.assertEqual(report["True"]["changed"], 0)
        self.assertEqual(report["omit_2023Q1"]["fired"], 0)
