from timing import check, aware, WINDOWS
import unittest, json, hashlib


class Timing(unittest.TestCase):
    def setUp(self):
        self.raw = json.dumps(dict(window=WINDOWS[0])).encode()
        self.seal = dict(
            panel=hashlib.sha256(self.raw).hexdigest(), frozen="2026-12-19T01:00:00Z"
        )

    def test_windows(self):
        self.assertEqual(check(self.raw, self.seal), {"2": 0, "3": 5})

    def test_tamper(self):
        with self.assertRaises(ValueError):
            check(self.raw + b" ", self.seal)

    def test_late(self):
        with self.assertRaises(ValueError):
            check(self.raw, dict(self.seal, frozen="2026-12-21T21:00:00Z"))

    def test_naive(self):
        with self.assertRaises(ValueError):
            aware("2026-12-21T21:00:00")
