import csv
import json
import unittest
from pathlib import Path
import selection_checks as s


class TestSelection(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(s.top({'a':.2,'b':.2+1e-13,'c':.1}),['a','b'])
        for x in ({},{'a':float('nan')}):
            with self.assertRaises(ValueError):
                s.top(x)

    def test_prior(self):
        def row(q,a,b):
            return q,dict(a=dict(sharpe=a),b=dict(sharpe=b))
        panel=[row('2021Q4',1,0),row('2022Q1',0,99),row('2022Q1',0,99),row('2023Q1',1,100)]
        self.assertEqual(s.prior_rule(panel,'2021Q4',['a','b']),['a','b'])
        self.assertEqual(s.prior_rule(panel,'2022Q1',['a','b']),['a'])
        self.assertEqual(s.prior_rule(panel[::-1],'2022Q1',['a','b']),['a'])
        self.assertEqual(s.prior_rule(panel,'2023Q1',['a','b']),['b'])

    def test_reject_duplicates(self):
        with self.assertRaises(ValueError):
            s.validate([dict(scenario='x',candidates=[dict(configuration='A7 baseline')]*6)],{})

    def test_years(self):
        self.assertEqual(s.annual([(str(2020+i)+'Q1',4) for i in range(5)]),[4,4])
        with self.assertRaises(ValueError):
            s.annual([('2020Q1',1)])

    def test_frozen(self):
        data=s.panel()
        stored=json.loads(Path(__file__).with_name('results.json').read_text())
        for k,options in s.SETS.items():
            r=s.analyze(data,options)
            self.assertEqual(r['n'],35)
            self.assertEqual(r['same_top'],{'all':4,'exclude_A10':8,'baseline_only':5}[k])
            for key,value in r['mean_gain'].items():
                self.assertAlmostEqual(value,stored[k]['mean_gain'][key],places=10)
            for key,pair in r['annual_interval'].items():
                for a,b in zip(pair,stored[k]['annual_interval'][key],strict=True):
                    self.assertAlmostEqual(a,b,places=10)
        self.assertAlmostEqual(stored['all']['mean_gain']['sharpe_gemini_minus_original'],.1713976869)
        self.assertLess(stored['baseline_only']['mean_gain']['sharpe_gemini_minus_prior'],0)
