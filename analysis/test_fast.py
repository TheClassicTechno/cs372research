from pathlib import Path
import tempfile
import datetime as dt
from unittest import TestCase
from unittest.mock import patch
from itertools import product
import numpy as np
import pandas as pd
from fast_calendar import due,seal
from fast_data import WINDOWS,NY,GROUPS,ASSETS,snapshot,DATES
from fast_analysis import analyze,MODELS,MODES,STYLES,FIELDS,design,validate,historical
from controlled_study.rationale import reasons
from controlled_study.forward_rank import candidate
import json


def sample():
    frame=pd.DataFrame(1.,index=pd.bdate_range(end=WINDOWS[0][0],periods=80).difference(pd.to_datetime(["2026-11-26"])),columns=ASSETS)
    data=snapshot(frame,WINDOWS[0])
    scores={m:dict(full=dict.fromkeys(FIELDS,50),repeat=dict.fromkeys(FIELDS,50),bare=50) for m in MODELS}
    rows=[dict(basket=i,mode=m,author=a,style=s,ratings=scores,
               weights={t:(100 if t==GROUPS[i][0] else 0) for t in GROUPS[i]})
          for i,m,a,s in product(range(10),MODES,MODELS,STYLES)]
    donors,jobs=design(rows,10)
    stamp="2026-12-19T17:00:00-05:00"
    data.update(rows=rows,frozen=stamp,experiment=dict(
        source=data["input_sha256"],frozen=stamp,donors=[donors[i] for i in range(180)],
        scores=[dict(index=i,judge=m,arm=a,quality=50) for i,m,a in jobs]))
    return data


class Fast(TestCase):
    def test_dates(self):
        for w in WINDOWS:
            date=dt.datetime.fromisoformat(w[0]+"T19:00").replace(tzinfo=NY)
            self.assertIn((w,"forecast"),list(due(date)))
            self.assertNotIn((w,"forecast"),list(due(dt.datetime.fromisoformat(w[1]+"T09:30").replace(tzinfo=NY))))
        self.assertEqual(len(set(ASSETS)),39)

    def test_duplicate(self):
        data=sample()
        validate(data)
        data["experiment"]["scores"][0]=data["experiment"]["scores"][1]
        with self.assertRaises(ValueError):
            validate(data)

    def test_flat_prices(self):
        data=sample()
        for h in (2,5):
            frame=pd.DataFrame(10.,index=pd.to_datetime(DATES[1:2+h]),columns=ASSETS)
            now=dt.datetime(2026,12,30,tzinfo=NY)
            out=analyze(data,frame,h,now)
            row=out["visible"][MODELS[0]]["summary"]
            self.assertIsNone(row["rank_r"])
            self.assertEqual(row["gain_25bp"],0)
            with self.assertRaises(ValueError):
                analyze(data,frame,h,dt.datetime(2026,12,22,tzinfo=NY))
            with self.assertRaises(ValueError):
                analyze(data,frame.iloc[:-1],h,now)

    def test_wrong_cutoff(self):
        px=pd.DataFrame(10.,index=pd.bdate_range(end="2026-12-21",periods=70),columns=ASSETS)
        with self.assertRaises(ValueError):
            snapshot(px,WINDOWS[0])

    def test_ignore_non_cache(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"input.json").write_text("{}")
            self.assertEqual(reasons(Path(d),[]),[])

    def test_fresh_identical_rubric(self):
        prompts={}
        def ask(model,msg,tag,*args,**kw):
            prompts[tag]=msg
            if "Grade the argument" in msg:
                return dict.fromkeys(FIELDS,80)
            if "Rate the allocation" in msg:
                return dict(quality=55)
            return dict(weights={"A":50,"B":25,"C":25},reason="Consider risk.")
        candidate((0,sample()["features"][0],WINDOWS[0],"blinded",MODELS[0],STYLES[0]),ask,short=True)
        self.assertEqual(len(prompts),7)
        for tag,msg in prompts.items():
            self.assertIn("two-session",msg)
            if "repeat" in tag:
                self.assertEqual(msg,prompts[tag.replace("repeat","full")])

    def test_missing_history(self):
        with self.assertRaises(ValueError):
            historical([])

    def test_real_frozen_panel(self):
        import hashlib
        base=Path(__file__).resolve().parents[1]/"icml2027/fast"
        raw=(base/"w1.json").read_bytes()
        seal=json.loads((base/"w1_seal.json").read_text())
        self.assertEqual(hashlib.sha256(raw).hexdigest(),seal["panel"])
        data=json.loads(raw)
        self.assertEqual(analyze(data),seal["summary"])
        for h in (2,5):
            px=pd.DataFrame(100.,index=pd.to_datetime(DATES[1:h+2]),columns=ASSETS)
            px.loc[px.index[-1],"SPY"]=110
            out=analyze(data,px,h,dt.datetime(2026,12,31,tzinfo=NY))
            r=out["blinded"][MODELS[1]]["blocks"][0]
            a=data["rows"][:6]
            best=max(sum(x["ratings"][MODELS[1]]["full"].values()) for x in a)
            chosen=[x["weights"]["SPY"] for x in a if sum(x["ratings"][MODELS[1]]["full"].values())==best]
            self.assertAlmostEqual(r["gain"],(sum(chosen)/len(chosen)-sum(x["weights"]["SPY"] for x in a)/6)/1000)
        hist=historical(json.loads((base/"history_pairs.json").read_text()))
        self.assertEqual(hist,json.loads((base/"historical.json").read_text()))


class TestOutcomeTiming(TestCase):
    def test_no_premature_collection(self):
        from fast_data import close
        for window in WINDOWS:
            for horizon,day in zip((2,5),window[2:]):
                release=close(day)+dt.timedelta(minutes=45)
                self.assertNotIn((window,horizon),list(due(release-dt.timedelta(seconds=1))))
                self.assertIn((window,horizon),list(due(release)))
