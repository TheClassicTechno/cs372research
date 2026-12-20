import unittest
from retry_diagnostics import diagnostic


class RetryChecks(unittest.TestCase):
    def test_groups(self):
        x = diagnostic([(True, -1, 3)] * 3 + [(False, 0, 3)] * 32)
        self.assertEqual(x["neutral_minus_first"], [35, 3, 3, 3])
        self.assertEqual(x["combined_minus_cap_by_trigger"]["True"], [3, -1])
        self.assertEqual(x["combined_minus_cap_by_trigger"]["False"], [32, 0])

    def test_missing(self):
        with self.assertRaises(ValueError):
            diagnostic([(False, 0, 0)] * 34)
