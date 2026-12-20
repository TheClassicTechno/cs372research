import unittest

from controlled import js, alloc, meanpair
from identify import panel, blinded


class Study(unittest.TestCase):
    def test_js(self):
        a, b = {"A": 1}, {"B": 1}
        self.assertEqual(js(a, a), 0)
        self.assertEqual(js(a, b), 1)
        self.assertEqual(meanpair([a, b]), {"A": 0.5, "B": 0.5})
        for w in ({"A": 101}, {"C": 100}, {"A": -1, "B": 101}):
            with self.assertRaises(ValueError):
                alloc({"weights": w}, ["A", "B"])

    @unittest.skipUnless(
        __import__("os").environ.get("DEBATE_ARCHIVE"), "Private archive required"
    )
    def test_blinded(self):
        for s, t in panel():
            a, opts, p = blinded(s, t, 17, True)
            self.assertIn(a, opts)
            self.assertGreater(len(opts), 1)
            self.assertEqual(a, blinded(s, t, 17, False)[0])

    def test_no_calls(self):
        from guarded import paid, A
        from unittest.mock import patch

        with patch.dict("os.environ", {"ALLOW_BILLED_RUN": "no"}):
            with self.assertRaises(RuntimeError):
                paid(A, [])


class Counts(unittest.TestCase):
    def test_recognition(self):
        from recognition_summary import summarize

        cases = [
            [str(i), m, s, 4, True, i % 4 == 0]
            for i in range(35)
            for m in ("a", "b")
            for s in (True, False)
        ]
        self.assertEqual(summarize(cases)["a_strong"]["expected"], 8.75)
        for malformed in (cases[:-1], cases + cases[:1]):
            with self.assertRaises(ValueError):
                summarize(malformed)
