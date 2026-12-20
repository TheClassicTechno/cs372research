"""Offline selection analysis and time-gated quote collection for three windows."""
import datetime as dt
import hashlib
import json
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from controlled_study.forward_rank import (NY, WINDOWS, MODELS, STYLES, MODES, FIELDS, REPO,
                                           valid_scores, check_time)
from price_panels import ASSETS, GROUPS, inputs, forward, load_frozen

HOLIDAYS = pd.to_datetime(["2026-11-26","2026-12-25","2027-01-01","2027-01-18"])


def sessions(start, end):
    return pd.bdate_range(start,end).difference(HOLIDAYS)


def verify(data):
    w = tuple(data["window"])
    if w not in WINDOWS:
        raise ValueError("Unknown dates")
    check_time(w,dt.datetime.fromisoformat(data["frozen"]))
    expected=set(product(range(3),MODES,MODELS,STYLES))
    for r in data["rows"]:
        k=(r["basket"],r["mode"],r["author"],r["style"])
        if k not in expected:
            raise ValueError("Duplicate or unknown decision")
        expected.remove(k)
        weights=r["weights"]
        if (not valid_scores(weights,GROUPS[k[0]]) or sum(weights.values())!=100 or
                any(type(x)!=int for x in weights.values()) or set(r["ratings"])!=set(MODELS)):
            raise ValueError("Invalid candidate")
        for v in r["ratings"].values():
            if not valid_scores(v["full"],FIELDS) or not valid_scores({"q":v["bare"]},["q"]):
                raise ValueError("Bad scores")
    if expected:
        raise ValueError("Incomplete panel")
    for group,names in zip(data["features"],GROUPS,strict=True):
        if set(group)!=set(names) or any(len(v)!=3 or not np.isfinite(v).all() for v in group.values()):
            raise ValueError("Invalid features")
    if w==WINDOWS[0]:
        seed=load_frozen(REPO/"icml2027/forward.json")
        if any(seed[k]!=data[k] for k in ("features","input_sha256")):
            raise ValueError("Features changed")
    return w


def pick(scores, returns):
    x=pd.Series(scores,dtype=float).round(10)
    y=pd.Series(returns,dtype=float).round(12)
    top=x==x.max()
    return dict(top=np.flatnonzero(top).tolist(),selected=float(y[top].mean()),
                gain=float(y[top].mean()-y.mean()),
                rank_r=float(x.rank().corr(y.rank())) if min(x.nunique(),y.nunique())>1 else None)


def evaluate(data, prices, now):
    w=verify(data)
    if now < dt.datetime.fromisoformat(w[2]+"T16:00").replace(tzinfo=NY):
        raise ValueError("Wait for exit close")
    if (not prices.index.equals(sessions(w[1],w[2])) or len(prices)!=11 or
            set(prices.columns)!=set(ASSETS) or not prices.columns.is_unique or
            not np.isfinite(prices.values).all() or (prices.values<=0).any()):
        raise ValueError("Incomplete market data")
    realized=prices.iloc[-1]/prices.iloc[0]-1
    results=[]
    primary=[]
    for i,names in enumerate(GROUPS):
        by_mode={}
        for mode in MODES:
            rows=sorted((r for r in data["rows"] if r["basket"]==i and r["mode"]==mode),
                        key=lambda r:(r["author"],r["style"]))
            weights=np.array([[r["weights"][t] for t in names] for r in rows])/100
            by_mode[mode]=weights
            returns=weights@realized[names].to_numpy()
            trend=weights@np.array([data["features"][i][t][0] for t in names])
            res=dict(basket=i,mode=mode,candidates=[[r["author"],r["style"]] for r in rows],
                     returns=returns.tolist(),uniform=float(returns.mean()),equal=float(realized[names].mean()),
                     from_equal=(abs(weights-1/len(names)).sum(axis=1)/2).tolist(),
                     trend=pick(trend,returns),judges={})
            if mode=="visible":
                res["from_blinded"]=(abs(weights-by_mode["blinded"]).sum(axis=1)/2).tolist()
            for judge in MODELS:
                scores=[r["ratings"][judge] for r in rows]
                full=np.array([sum(v["full"].values())/4 for v in scores])
                bare=pick([v["bare"] for v in scores],returns)
                rated=pick(full,returns)
                other=np.array([r["author"]!=judge for r in rows])
                rated.update(bare=bare,over_bare=rated["selected"]-bare["selected"],
                             over_trend=rated["selected"]-res["trend"]["selected"],
                             over_equal=rated["selected"]-res["equal"],
                             cross_indices=np.flatnonzero(other).tolist(),cross=pick(full[other],returns[other]),
                             same_indices=np.flatnonzero(~other).tolist(),same=pick(full[~other],returns[~other]))
                res["judges"][judge]=rated
            results.append(res)
            if mode=="blinded":
                primary.append(res["judges"][MODELS[1]]["gain"])
    summary={}
    for mode in MODES:
        summary[mode]={}
        for judge in MODELS:
            rows=[x["judges"][judge] for x in results if x["mode"]==mode]
            means={k:float(np.mean([row[k] for row in rows]))
                   for k in ("gain","over_bare","over_trend","over_equal")}
            means["cross_gain"]=float(np.mean([row["cross"]["gain"] for row in rows]))
            means["same_gain"]=float(np.mean([row["same"]["gain"] for row in rows]))
            summary[mode][judge]=means
    return dict(window=w,primary=float(np.mean(primary)),summary=summary,cases=results)


def collect(action, index, folder):
    import yfinance as yf
    w=WINDOWS[index]
    now=dt.datetime.now(NY)
    path=REPO/f"icml2027/ranking_{w[0]}.json"
    if action=="prepare":
        check_time(w,now)
        if index==0 or path.exists():
            raise ValueError("Use the frozen inputs")
        start=(pd.Timestamp(w[0])-pd.Timedelta(days=120)).date()
        end=w[0]
    elif action=="evaluate":
        if now < dt.datetime.fromisoformat(w[2]+"T16:00").replace(tzinfo=NY):
            raise ValueError("Wait for exit close")
        raw_panel=path.read_bytes()
        if index==0 and hashlib.sha256(raw_panel).hexdigest()!="4cac915e3281ff3547b28ef26c76e42b8ea4381ca266060135f054a16f1262d3":
            raise ValueError("Ranking panel changed")
        data=json.loads(raw_panel)
        if verify(data)!=w:
            raise ValueError("Wrong window")
        start,end=w[1:]
    else:
        raise ValueError("Choose prepare or evaluate")
    if folder.exists():
        raise FileExistsError(folder)
    px=yf.download(ASSETS,start=start,end=(pd.Timestamp(end)+pd.Timedelta(days=1)).date(),
                   auto_adjust=False,progress=False)["Close"]
    raw=px.to_csv().encode()
    digest=hashlib.sha256(raw).hexdigest()
    if action=="prepare":
        if len(px)<61 or not px.columns.is_unique or not px.index[-61:].equals(sessions(px.index[-61],end)):
            raise ValueError("Review trailing quotes")
        out=dict(features=inputs(px,w[0]),input_sha256=digest,cutoff=end)
    else:
        out=evaluate(data,px,now)
        out.update(price_sha256=digest,panel_sha256=hashlib.sha256(raw_panel).hexdigest())
        if index==0:
            from score_reasons import analyze
            extra=(REPO/"icml2027/explanations.json").read_bytes()
            if hashlib.sha256(extra).hexdigest()!="12ab9b45d53a0faef962274a0234681b9616b74f877d4fbc8a31e445de26d32c":
                raise ValueError("Explanation record changed")
            out["rationale"]=analyze(data,json.loads(extra),out["cases"])
            out["original_pilot"]=forward(px,load_frozen(REPO/"icml2027/forward.json"))
    out["retrieved"]=dt.datetime.now(NY).isoformat()
    folder.mkdir()
    (folder/"prices.csv").write_bytes(raw)
    (folder/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    action,cutoff,target=sys.argv[1:]
    collect(action,[w[0] for w in WINDOWS].index(cutoff),Path(target))
