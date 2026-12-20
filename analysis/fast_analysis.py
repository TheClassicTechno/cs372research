"""Offline scoring of new forecasts and the historical input sensitivity."""
import json,sys,datetime as dt
from pathlib import Path
from itertools import product
from statistics import mean
import numpy as np
from fast_data import NY,GROUPS,WINDOWS,ASSETS,DATES,close
from controlled_study.forward_rank import check_time,valid_scores,MODELS,MODES,FIELDS,STYLES
from controlled_study.rationale import design,ARMS
from rank_outcomes import pick
COSTS=(0,5,10,25)


def weights(row,names):
    v=row["weights"]
    if not valid_scores(v,names) or sum(v.values())!=100 or any(type(t)!=int for t in v.values()):
        raise ValueError("Invalid weights")
    return np.array([v[k]/100 for k in names])


def validate(data):
    w=tuple(data["window"])
    if w not in WINDOWS:
        raise ValueError("Window")
    ex=data["experiment"]
    for obj in (data,ex):
        check_time(w[:3],dt.datetime.fromisoformat(obj["frozen"]))
    if ex["source"]!=data["input_sha256"]:
        raise ValueError("Changed input")
    for names,g in zip(GROUPS,data["features"],strict=True):
        if set(names)!=set(g) or not all(len(v)==3 and np.isfinite(v).all() for v in g.values()):
            raise ValueError("Features")
    rows=data["rows"]
    for row,key in zip(rows,product(range(10),MODES,MODELS,STYLES),strict=True):
        if (row["basket"],row["mode"],row["author"],row["style"])!=key:
            raise ValueError("Candidate join")
        weights(row,GROUPS[key[0]])
        for m in MODELS:
            r=row["ratings"][m]
            if not all(valid_scores(r[k],FIELDS) for k in ("full","repeat")) or not valid_scores({"q":r["bare"]},["q"]):
                raise ValueError("Rating")
    donors,jobs=design(rows,10)
    if ex["donors"]!=[donors[i] for i in range(180)]:
        raise ValueError("Mismatched donor")
    scores={}
    for r,job in zip(ex["scores"],jobs,strict=True):
        if job!=(r["index"],r["judge"],r["arm"]) or not valid_scores({"q":r["quality"]},["q"]):
            raise ValueError("Rating join")
        scores[job]=r["quality"]
    return scores


def top(v):
    return np.flatnonzero(v==np.max(v)).tolist()


def turnover(x):
    return np.abs(x-1/x.shape[-1]).sum(axis=-1)/2


def analyze(data,prices=None,horizon=None,now=None):
    scores=validate(data)
    w=data["window"]
    if prices is not None:
        if horizon not in (2,5):
            raise ValueError("Horizon")
        end=w[2 if horizon==2 else 3]
        if now<close(end):
            raise ValueError("Future prices")
        if ([str(x.date()) for x in prices.index]!=DATES[DATES.index(w[1]):DATES.index(end)+1]
            or set(prices.columns)!=set(ASSETS) or not prices.columns.is_unique
            or not np.isfinite(prices.values).all() or (prices.values<=0).any()):
            raise ValueError("Check trading calendar and prices")
        returns=prices.iloc[-1]/prices.iloc[0]-1
    out={}
    for mode,m in product(MODES,MODELS):
        blocks=[]
        for i,names in enumerate(GROUPS):
            ids=[j for j,r in enumerate(data["rows"]) if (r["basket"],r["mode"])==(i,mode)]
            rows=[data["rows"][j] for j in ids]
            alloc=np.array([weights(row,names) for row in rows])
            own=np.array([row["author"]==m for row in rows])
            full,repeat=[np.array([mean(row["ratings"][m][k].values()) for row in rows]) for k in ("full","repeat")]
            arms={a:np.array([scores[j,m,a] for j in ids]) for a in ARMS}
            r=dict(same_top=int(top(full)==top(repeat)),absolute_change=float(abs(full-repeat).mean()),
                   own_gap=float(full[own].mean()-full[~own].mean()),turnover=float(turnover(alloc).mean()),
                   distinct=len(np.unique(alloc,axis=0)))
            for a in ARMS[1:]:
                r["original_minus_"+a]=float((arms["original"]-arms[a]).mean())
                r["changed_"+a]=int(top(arms["original"])!=top(arms[a]))
            if prices is not None:
                ret=returns[names].to_numpy()
                y=alloc@ret
                rated=pick(full,y)
                trend=alloc@np.array([data["features"][i][t][0] for t in names])
                r.update(gain=rated["gain"],selected=rated["selected"],uniform=float(y.mean()),
                         rank_r=rated["rank_r"],over_equal=float(rated["selected"]-ret.mean()),
                         over_trend=rated["selected"]-pick(trend,y)["selected"],
                         over_bare=rated["selected"]-pick([x["ratings"][m]["bare"] for x in rows],y)["selected"],
                         same_gain=pick(full[own],y[own])["gain"],cross_gain=pick(full[~own],y[~own])["gain"])
                for a in ARMS[1:]:
                    r["return_over_"+a]=pick(arms["original"],y)["selected"]-pick(arms[a],y)["selected"]
                for cost in COSTS:
                    r[f"gain_{cost}bp"]=pick(full,y-turnover(alloc)*cost/10000)["gain"]
            blocks.append(r)
        summary={k:mean(v) if (v:=[b[k] for b in blocks if b[k] is not None]) else None for k in blocks[0]}
        out.setdefault(mode,{})[m]=dict(summary=summary,blocks=blocks)
    return out


def historical(records):
    base=Path(__file__).resolve().parents[1]/"data-pipeline/daily_prices/data"
    paired={}
    for r in records:
        key=(r["scenario"],r["model"])
        if r["arm"] in paired.setdefault(key,{}):
            raise ValueError("Duplicate")
        paired[key][r["arm"]]=r
    names=set(k for k,m in paired)
    if len(names)!=35 or set(paired)!=set(product(names,MODELS)):
        raise ValueError("Historical coverage")
    results={}
    for m in MODELS:
        blocks=[]
        for name in sorted(names):
            d=paired[name,m]
            if set(d)!={"vintage","memo"} or d["memo"]["quarter"]!=d["vintage"]["quarter"]:
                raise ValueError("Missing pair")
            q=d["memo"]["quarter"]
            keys=d["memo"]["weights"].keys()|d["vintage"]["weights"].keys()
            dates=None
            rets={}
            for t in keys:
                p=json.loads((base/t/(q[:4]+"_"+q[4:]+".json")).read_text())["daily_close"]
                cal=[x["date"] for x in p]
                if (dates is not None and dates!=cal) or sorted(set(cal))!=cal or len(cal)<2:
                    raise ValueError("Dates")
                dates=cal
                rets[t]=p[-1]["close"]/p[0]["close"]-1
            item={}
            a,b=[d[k]["weights"] for k in ("memo","vintage")]
            item["moved"]=sum(abs(a.get(t,0)-b.get(t,0)) for t in keys)/2
            for k,v in d.items():
                w=v["weights"]
                if abs(sum(w.values())-1)>1e-8 or min(w.values())<0:
                    raise ValueError("Invalid allocation")
                item[k]=sum(w[t]*rets[t] for t in w)
                # All available symbols, including those with zero requested weight.
                universe=v["universe"]
                if not set(w)<=set(universe):
                    raise ValueError("Asset")
                item[k+"_turnover"]=sum(abs(w.get(t,0)-1/len(universe)) for t in universe)/2
            for c in COSTS:
                item[f"delta_{c}bp"]=item["vintage"]-item["memo"]-c*(item["vintage_turnover"]-item["memo_turnover"])/10000
            blocks.append(item)
        results[m]={k:mean(r[k] for r in blocks) for k in blocks[0]}
    return results
