import unittest
import datetime as dt
from controlled_study.rationale import panel,design,run,NY,message,ARMS


def simulated():
    d=panel()
    return run(d,["test"]*54,lambda *a,**k:{"quality":50},lambda:dt.datetime(2026,12,19,tzinfo=NY))


class TestReasons(unittest.TestCase):
    def test_randomization(self):
        d=panel()
        donors,jobs=design(d["rows"])
        self.assertEqual(len(set(jobs)),432)
        self.assertEqual(sorted(donors.values()),list(range(54)))
        for i,j in donors.items():
            self.assertNotEqual(i,j)
            for k in ("basket","mode"):
                self.assertEqual(d["rows"][i][k],d["rows"][j][k])
        self.assertEqual(len(simulated()["scores"]),432)

    def test_constant_inputs(self):
        d=panel()
        donors,_=design(d["rows"])
        messages=[message(d,list(map(str,range(54))),donors,0,a) for a in ARMS]
        self.assertEqual(len(set(messages)),4)
        self.assertEqual(len({m.split(',"reason"')[0].split('},')[0] for m in messages}),1)

    def test_join_and_invalid(self):
        from score_reasons import analyze
        data=panel()
        exp=simulated()
        result=analyze(data,exp)
        self.assertEqual(result["same_weights"],6)
        for v in result["blinded"].values():
            self.assertEqual(v["original_minus"]["absent"]["changed"],0)
        exp["scores"][1]=exp["scores"][0]
        with self.assertRaises(ValueError):
            analyze(data,exp)

    def test_known_selection(self):
        from score_reasons import analyze
        from rank_outcomes import evaluate,ASSETS,sessions,MODELS
        import pandas as pd
        data=panel()
        exp=simulated()
        prices=pd.DataFrame(100.,index=sessions(*data["window"][1:]),columns=ASSETS)
        prices.loc[prices.index[-1],"SPY"]=110
        realized=evaluate(data,prices,dt.datetime(2027,1,7,tzinfo=NY))["cases"]
        for r in exp["scores"]:
            if r["arm"]=="original" and r["index"]==0:
                r["quality"]=100
        expected=(data["rows"][0]["weights"]["SPY"]-sum(v["weights"]["SPY"] for v in data["rows"][:6])/6)/1000
        got=analyze(data,exp,realized)["blinded"][MODELS[1]]["original_minus"]["absent"]
        self.assertAlmostEqual(got["return_gap"],expected/3)
        self.assertEqual(got["changed"],1)

    def test_actual_full_pipeline(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        import json
        import pandas as pd
        from rank_outcomes import ASSETS,sessions,collect
        from pathlib import Path
        import yfinance
        w=panel()["window"]
        prices=pd.DataFrame(100.,index=sessions(*w[1:]),columns=ASSETS)
        with TemporaryDirectory() as tmp,patch("yfinance.download",return_value={"Close":prices}),patch("rank_outcomes.dt") as clock:
            clock.datetime.now.return_value=dt.datetime(2027,1,7,tzinfo=NY)
            clock.datetime.fromisoformat=dt.datetime.fromisoformat
            root=Path(tmp)/"out"
            collect("evaluate",0,root)
            result=json.loads((root/"report.json").read_text())
            self.assertEqual(result["primary"],0)
            self.assertEqual(len(result["original_pilot"]),3)
            self.assertEqual(result["rationale"]["blinded"]["gemini-2.5-flash-lite"]["original_minus"]["absent"]["return_gap"],0)
