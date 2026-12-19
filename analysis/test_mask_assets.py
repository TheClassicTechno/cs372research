import unittest
from mask_assets import Mask, validate

class MaskTests(unittest.TestCase):
    def setUp(self):
        self.m = Mask('Q1',17)

    def test_references(self):
        a = self.m.encode['AAPL']
        self.assertEqual(self.m.render('Apple [AAPL-RET60] _AAPL_ cost _CASH_'),
                         f'{a} [{a}-RET60] _{a}_ cost _CASH_')
        self.assertEqual(self.m.render('JPMorgan Chase'), self.m.render('JPM'))

    def test_fail_closed(self):
        for s in ('[MS-RET]', 'microsoft', 'iPhone', 'Meta', 'J&J'):
            with self.assertRaises(ValueError):
                validate(s, True)
        with self.assertRaises(ValueError):
            self.m.render('Asset010')

    def test_stronger(self):
        self.assertEqual(self.m.render('iPhone',True),'[REDACTED]')
        self.assertEqual(self.m.render('iPhone'),'iPhone')

    def test_roundtrip(self):
        self.assertNotEqual(Mask('Q1',29).encode,self.m.encode)
        self.assertEqual(len(set(self.m.encode.values())),len(self.m.encode))
        w = {self.m.encode['MS']:0.7,'_CASH_':0.3}
        self.assertEqual(self.m.portfolio(w,['MS','_CASH_']),{'MS':0.7,'_CASH_':0.3})
        for invalid in (w,{}, {'FAKE':1}):
            with self.assertRaises(ValueError):
                self.m.portfolio(invalid,['MSFT'])

class LocalPortfolioTest(unittest.TestCase):
    def test_saved_allocations(self):
        import json
        import os
        from pathlib import Path
        if 'DEBATE_ARCHIVE' not in os.environ:
            self.skipTest('Set DEBATE_ARCHIVE to test the private archive')
        root = Path(os.environ['DEBATE_ARCHIVE'])
        rows = json.loads((root/'PACKAGE_MANIFEST.json').read_text())['runs']
        self.assertEqual(len(rows),210)
        for row in rows:
            run = root/row['path']
            weights = json.loads((run/'final/final_portfolio.json').read_text())
            memo, = run.rglob('memo.txt')
            assets, = [line.split(': ')[1].split(', ') for line in memo.read_text().splitlines()
                       if line.startswith('- Allocation universe: ')]
            for seed in (17,29):
                mask = Mask(row['scenario'],seed)
                encoded = json.loads(mask.render(json.dumps(weights),strong=True))
                self.assertEqual(mask.portfolio(encoded,assets),weights)
