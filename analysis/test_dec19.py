import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
from price_panels import inputs, forward, ASSETS, GROUPS, read_prices
from sec_dates import records
from vintage_audit import parse
from gemini_audit import parse as judge


class Checks(unittest.TestCase):
    def test_vintages(self):
        raw = "observation_date,CPIAUCSL_20211231\n2020-11-01,100\n2021-11-01,102\n2022-01-01,200"
        self.assertEqual(parse(raw,"CPIAUCSL","2021-12-31"), ("2021-11-01",2))
        with self.assertRaises(ValueError):
            parse(raw,"CPIAUCSL","2022-01-01")

    def test_time(self):
        self.assertEqual(list(records(dict(form=["10-Q"],filingDate=["2021-06-30"],
            acceptanceDateTime=["2021-07-01T00:10:00Z"])))[0][1],"2021-06-30")

    def test_rank(self):
        p=Path(__file__).resolve().parents[1]/"icml2027"
        a,b=[json.loads((p/f).read_text()) for f in ("gemini_results.json","recheck.json")]
        self.assertEqual(a["same_top"],b["same"])
        self.assertAlmostEqual(a["gain"][0],b["gains"][1])
        self.assertAlmostEqual(a["gain_change"][0],b["gains"][1]-b["gains"][0])
        self.assertEqual(a["above_uniform"],b["wins"][1])
        self.assertEqual(a["tied"],b["ties"][1])
        with self.assertRaises(ValueError):
            judge({"modelVersion":"wrong"})

    def test_freeze(self):
        p=pd.DataFrame(1.,index=pd.bdate_range(end="2026-12-18",periods=61),columns=ASSETS)
        self.assertEqual(inputs(p)[0]["SPY"],[0,0,0])
        with self.assertRaises(ValueError):
            inputs(p.iloc[:-1])
        with self.assertRaises(ValueError):
            read_prices({"Meta Data":{"2. Symbol":"IBM"}},"KO")

    def test_forward(self):
        dates=pd.bdate_range("2026-12-21","2027-01-06").difference(pd.to_datetime(["2026-12-25","2027-01-01"]))
        f=pd.DataFrame(100.,index=dates,columns=ASSETS)
        f.loc[dates[-1],"SPY"]=110
        p=Path(__file__).resolve().parents[1]/"icml2027/forward.json"
        c=json.loads(p.read_text())
        self.assertAlmostEqual(forward(f,c)[0]["equal"],.1/3)
        with self.assertRaises(ValueError):
            forward(f.iloc[:-1],c)
        f.iloc[1,0]=np.nan
        with self.assertRaises(ValueError):
            forward(f,c)

    def test_wrong_session_and_incomplete_portfolios(self):
        from copy import deepcopy
        p=Path(__file__).resolve().parents[1]/"icml2027/forward.json"
        c=json.loads(p.read_text())
        dates=pd.bdate_range("2026-12-21","2027-01-06").difference(pd.to_datetime(["2026-12-25","2027-01-01"]))
        f=pd.DataFrame(100.,index=dates,columns=ASSETS)
        with self.assertRaises(ValueError):
            forward(f.rename(index={dates[3]:pd.Timestamp("2026-12-25")}),c)
        bad=deepcopy(c)
        bad["allocations"][0].pop("claude-haiku-5-5")
        with self.assertRaises(ValueError):
            forward(f,bad)
        bad=deepcopy(c)
        bad["allocations"][0]["claude-haiku-5-5"]["SPY"]=np.nan
        with self.assertRaises(ValueError):
            forward(f,bad)

    def test_committed_bytes_and_exit_time(self):
        from price_panels import load_frozen, require_closed
        from tempfile import TemporaryDirectory
        p=Path(__file__).resolve().parents[1]/"icml2027/forward.json"
        self.assertEqual(load_frozen(p),json.loads(p.read_text()))
        with TemporaryDirectory() as tmp:
            changed=Path(tmp)/"changed.json"
            changed.write_bytes(p.read_bytes()+b" ")
            with self.assertRaises(ValueError):
                load_frozen(changed)
        with self.assertRaises(ValueError):
            require_closed(pd.Timestamp("2027-01-06T20:59:00Z"))
        require_closed(pd.Timestamp("2027-01-06T21:30:00Z"))
