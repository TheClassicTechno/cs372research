"""Use a distinct locked cache per preregistered window, including retries."""
import sys, json, itertools, datetime as dt, fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fast_data import WINDOWS,NY,GROUPS
from forward_rank import check_time,MODELS,STYLES,MODES,REPO,candidate
import rationale,guarded


def run(data):
    window=tuple(data["window"])
    if window not in WINDOWS or [set(g) for g in data["features"]]!=list(map(set,GROUPS)):
        raise ValueError("Wrong dates or assets")
    now=lambda:dt.datetime.now(NY)
    check_time(window[:3],now())
    jobs=[(i,g,window,m,a,s) for i,g in enumerate(data["features"])
          for m,a,s in itertools.product(MODES,MODELS,STYLES)]
    def ask(*args,**kwargs):
        check_time(window[:3],now())
        return guarded.ask(*args,**kwargs)
    with ThreadPoolExecutor(22) as pool:
        data["rows"]=list(pool.map(lambda job:candidate(job,ask,short=True),jobs))
    data["frozen"]=now().isoformat()
    texts=rationale.reasons(guarded.ROOT,data["rows"])
    data["experiment"]=rationale.run(data,texts,ask,now,short=True)
    return data


if __name__=="__main__":
    root=guarded.ROOT.resolve()
    if root.is_relative_to(REPO) or sys.argv[1:]!=["--live"]:
        raise ValueError("Use a private directory and --live")
    data=json.loads((root/"input.json").read_text())
    if root.name!=data["window"][0]:
        raise ValueError("Wrong study cache")
    for m,limit in zip(MODELS,[1,.45]):
        guarded.rates[m]=(*guarded.rates[m][:2],limit)
    with (root/"lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=root/"panel.json"
        if dest.exists():
            raise FileExistsError(dest)
        result=run(data)
        with dest.open("x") as f:
            json.dump(result,f,allow_nan=False,indent=1)
