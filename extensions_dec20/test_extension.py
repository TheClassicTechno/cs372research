import unittest, os
import pilot as p


class Tests(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(p.quarter("2022-12-31"), "2023Q1")
        self.assertEqual(p.quarter("2021-09-30"), "2021Q4")

    @unittest.skipUnless(os.environ.get("VINTAGES"), "cached vintages required")
    def test_vintage(self):
        x = p.finance()
        self.assertEqual(x["selection"]["all_four_match"], [0, None])
        self.assertEqual(len(x["differences"]), 12)
        self.assertAlmostEqual(
            x["selection"]["all"][1],
            p.read(p.root / "robustness_dec19/results.json")["scenario_average"][2],
        )

    def test_aggregate(self):
        self.assertTrue(p.read("results.json"))

    def test_seal(self):
        base = p.root / "icml2027/fast"
        panel = base / "w1.json"
        seal = p.read(base / "w1_seal.json")
        p.verify_freeze(panel, seal)
        for invalid in [
            dict(panel="changed"),
            dict(frozen="2026-12-21T14:30:00+00:00"),
            dict(frozen="2026-12-18T09:00:00-05:00"),
            dict(frozen="2026-12-19T13:00:00"),
        ]:
            with self.assertRaises(ValueError):
                p.verify_freeze(panel, {**seal, **invalid})

    def test_annual_contrast(self):
        x = p.read("results.json")
        self.assertEqual(sum(x["years"].values()), 31)
        self.assertAlmostEqual(x["selection"]["omit_2023Q1"][1], 0.13051615274093367)
        self.assertLess(x["omit_year_ci"][0], 0)
        self.assertGreater(x["omit_year_ci"][1], 0)
