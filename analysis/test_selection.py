import unittest
import numpy as np
from selection import analyze, panel, weight


class Selection(unittest.TestCase):
    def test_ties(self):
        np.testing.assert_equal(weight([.7, .8, .8 + 1e-14]), [0, .5, .5])
        with self.assertRaises(ValueError):
            weight([.4, np.nan])

    def test_missing(self):
        with self.assertRaises(ValueError):
            analyze(panel().iloc[1:])

    def test_reference(self):
        x = panel()
        result = analyze(x.sample(frac=1, random_state=5))
        for s, key in [('rho_bar', 'sharpe'), ('fresh', 'fresh_sharpe')]:
            gains = []
            for _, g in x.groupby('scenario_id'):
                top = g[s].round(10) == round(g[s].max(), 10)
                gains.append(g.loc[top].sharpe.mean() - g.sharpe.mean())
            self.assertAlmostEqual(result['by_scenario'][key][0], np.mean(gains))
        x['rho_bar'] = 1.
        self.assertAlmostEqual(analyze(x)['by_scenario']['sharpe'][0], 0.)

    def test_stability(self):
        x = panel()
        result = analyze(x)
        for k, digits in [("same", 10), ("same_at_four", 4)]:
            matches = 0
            for _, g in x.groupby("scenario_id"):
                first = g.rho_bar == g.rho_bar.max()
                new = g.fresh.round(digits)
                matches += first.equals(new == new.max())
            self.assertEqual(matches, result[k])
