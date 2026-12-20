"""Run only after a scheduled close. Never backfill missed predictions."""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd
from fast_data import WINDOWS,NY,ASSETS,close,snapshot
from fast_analysis import analyze
from controlled_study.forward_rank import check_time


def due(now):
    for w in WINDOWS:
        if close(w[0])+dt.timedelta(minutes=45)<=now<dt.datetime.fromisoformat(w[1]+"T08:30").replace(tzinfo=NY):
            yield w,"forecast"
        for h,end in zip((2,5),w[2:]):
            if now>=close(end)+dt.timedelta(minutes=45):
                yield w,h


def store(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,allow_nan=False,indent=1))
    if path.exists():
        raise FileExistsError(path)
    temp.rename(path)


def prices(start,end,assets):
    import yfinance as yf
    raw=yf.download(assets,start=start,end=(pd.Timestamp(end)+pd.Timedelta(days=1)).date(),
                    auto_adjust=False,actions=True,progress=False)
    return raw["Close"],raw["Stock Splits"]


def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(folder,w,now):
    check_time(w[:3],now)
    data=json.loads((folder/"panel.json").read_text())
    if tuple(data["window"])!=w:
        raise ValueError("Incorrect panel")
    inputs=json.loads((folder/"input.json").read_text())
    if any(data[k]!=inputs[k] for k in ("window","features","input_sha256")):
        raise ValueError("Changed inputs")
    summary=analyze(data)
    store(folder/"seal.json",dict(frozen=now.isoformat(),panel=hashfile(folder/"panel.json"),summary=summary))


def forecast(folder,w,base):
    if (folder/"seal.json").exists():
        return
    if not (folder/"input.json").exists():
        frame,_=prices((pd.Timestamp(w[0])-pd.Timedelta(days=120)).date(),w[0],ASSETS)
        data=snapshot(frame,w)
        frame.to_csv(folder/"history.csv")
        store(folder/"input.json",data)
    if not (folder/"panel.json").exists():
        subprocess.run([sys.executable,str(base/"fastlaunch"),w[0],
                        "analysis/controlled_study/fast_run.py","--live"],check=True)
    seal(folder,w,dt.datetime.now(NY))


def outcome(folder,w,h,now):
    target=folder/f"result-{h}.json"
    if target.exists():
        return
    seal_data=json.loads((folder/"seal.json").read_text())
    check_time(w[:3],dt.datetime.fromisoformat(seal_data["frozen"]))
    if hashfile(folder/"panel.json")!=seal_data["panel"]:
        raise ValueError("Panel changed")
    data=json.loads((folder/"panel.json").read_text())
    end=w[2 if h==2 else 3]
    px,splits=prices(w[1],end,ASSETS)
    if (not splits.index.equals(px.index) or set(splits.columns)!=set(ASSETS)
            or splits.isna().any().any() or (splits.iloc[1:]!=0).any().any()):
        raise ValueError("Corporate action review needed")
    results=analyze(data,px,h,now)
    path=folder/f"closes-{h}.csv"
    px.to_csv(path)
    store(target,dict(summary=results,horizon=h,asof=now.isoformat(),panel=seal_data["panel"],prices=hashfile(path)))


def tick(base):
    now=dt.datetime.now(NY)
    root=base/"fast"
    failures=[]
    for w,action in sorted(due(now),key=lambda x:x[1]!="forecast"):
        folder=root/w[0]
        folder.mkdir(exist_ok=True)
        try:
            if action=="forecast":
                forecast(folder,w,base)
            elif (folder/"seal.json").exists():
                outcome(folder,w,action,now)
            else:
                print(now,w[0],"unavailable, no pre-entry seal")
        except Exception as e:
            failures.append((w[0],action,type(e).__name__))
    if now>=close("2027-01-06")+dt.timedelta(minutes=45) and not (base/"exit1").exists():
        from rank_outcomes import collect
        collect("evaluate",0,base/"exit1")
    if failures:
        raise RuntimeError(failures)
    print(now,"check complete")


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)!=3 or sys.argv[2]!="--scheduled":
        raise SystemExit("Explicit schedule required")
    base=Path(sys.argv[1]).resolve()
    with (base/"calendar.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tick(base)
