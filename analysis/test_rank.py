import unittest
import datetime as dt
from pathlib import Path
import json
from controlled_study.forward_rank import (NY,WINDOWS,FIELDS,generate,validate_mask,check_time,REPO)


def fake(model,msg,tag,*args,**kw):
    if "Grade the argument" in msg:
        return dict.fromkeys(FIELDS,85)
    if "Rate the allocation" in msg:
        return {"quality":50}
    w={"A":50,"B":25,"C":25}
    if '"D"' in msg:
        w["D"]=0
    return dict(weights=w,reason="Consider uncertainty.")


def example():
    return generate(json.loads((REPO/"icml2027/forward.json").read_text()),WINDOWS[0],
                    fake,lambda:dt.datetime(2026,12,19,tzinfo=NY))


class Rank(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(len(example()["rows"]),54)

    def test_dates(self):
        for value in ["2026-12-18T15:59","2026-12-21T09:30"]:
            with self.assertRaises(ValueError):
                check_time(WINDOWS[0],dt.datetime.fromisoformat(value).replace(tzinfo=NY))

    def test_mask(self):
        for s in ["2026-12-18","price $134","AAPL","Apple"]:
            with self.assertRaises(ValueError):
                validate_mask(s,["AAPL"])


class Outcomes(unittest.TestCase):
    def test_ties(self):
        from rank_outcomes import pick
        r=pick([1,1,0],[.06,.04,-.04])
        self.assertEqual(r["top"],[0,1])
        self.assertAlmostEqual(r["gain"],.03)
        self.assertIsNone(pick([1,1,1],[.06,.04,-.04])["rank_r"])

    def test_all_windows(self):
        from rank_outcomes import sessions,evaluate,ASSETS
        import pandas as pd
        for w in WINDOWS:
            data=example()
            data["window"]=w
            data["frozen"]=w[0]+"T17:00:00-05:00"
            px=pd.DataFrame(100.,index=sessions(*w[1:]),columns=ASSETS)
            self.assertEqual(len(px),11)
            now=dt.datetime.fromisoformat(w[-1]+"T16:30:00-05:00")
            with self.assertRaises(ValueError):
                evaluate(data,px,now-dt.timedelta(hours=1))
            result=evaluate(data,px,now)
            self.assertEqual(result["primary"],0)
            self.assertEqual(len(result["cases"]),9)
            with self.assertRaises(ValueError):
                evaluate(data,px.iloc[:-1],now)
            data["rows"].pop()
            with self.assertRaises(ValueError):
                evaluate(data,px,now)

    def test_known_gain(self):
        from rank_outcomes import sessions,evaluate,ASSETS,MODELS
        import pandas as pd
        data=example()
        px=pd.DataFrame(100.,index=sessions(*WINDOWS[0][1:]),columns=ASSETS)
        px.loc[px.index[-1],"SPY"]=110
        for i,r in enumerate(data["rows"][:6]):
            r["weights"]={"SPY":100 if i==0 else 0,"GLD":0 if i==0 else 100,"TLT":0}
            r["ratings"][MODELS[1]]["full"]=dict.fromkeys(FIELDS,100 if i==0 else 0)
        out=evaluate(data,px,dt.datetime(2027,1,7,tzinfo=NY))
        self.assertAlmostEqual(out["primary"],.1*5/6/3)
        self.assertAlmostEqual(out["cases"][0]["judges"][MODELS[1]]["rank_r"],1)

    def test_agreement(self):
        from check_rank import summarize
        data=example()
        for result in summarize(data).values():
            self.assertEqual(result["same_top_set"],3)
            self.assertEqual(result["distinct_weights"],[1,1,1])

    def test_live_panel_with_synthetic_prices(self):
        from rank_outcomes import sessions,evaluate,ASSETS,MODELS
        import pandas as pd
        data=json.loads((REPO/"icml2027/ranking_2026-12-18.json").read_text())
        px=pd.DataFrame(100.,index=sessions(*WINDOWS[0][1:]),columns=ASSETS)
        out=evaluate(data,px,dt.datetime(2027,1,7,tzinfo=NY))
        self.assertAlmostEqual(out["summary"]["blinded"][MODELS[1]]["gain"],0)
        self.assertTrue(all(x["judges"][MODELS[0]]["rank_r"] is None for x in out["cases"]))

    def test_probe(self):
        from controlled_study.rank_probe import cases,run
        data=example()
        self.assertAlmostEqual(sum(1/len(names) for _,_,names,_ in cases(data)),3)
        def ask(model,text,tag,*args,**kw):
            return {"ticker":tag.split("-")[2]}
        results=run(data,ask)
        self.assertEqual(len(results),22)
        self.assertTrue(all(x["correct"] for x in results))
