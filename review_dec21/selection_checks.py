"""Post hoc comparisons on fixed public scores. Standard library, Python 3.10+."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]
ALL = tuple(f"A{a} {b}" for a in (7, 8, 10) for b in ("baseline", "treatment"))
SETS = {"all": ALL, "exclude_A10": ALL[:4], "baseline_only": ALL[::2]}


def panel():
    with (ROOT / "analysis/rq1/per_run_results.csv").open() as f:
        raw = list(csv.DictReader(f))
    keyed = {(r["scenario_id"], "A"+r["ablation_id"]+" "+r["condition"]): r for r in raw}
    if len(keyed) != len(raw) or len(raw) != 210:
        raise ValueError("Missing or duplicate archived runs")
    entries = json.loads((ROOT / "icml2027/gemini_results.json").read_text())["selections"]
    return validate(entries, keyed)


def validate(entries, keyed):
    scenarios = {}
    for item in entries:
        ident = item["scenario"]
        rows = {r["configuration"]:r for r in item["candidates"]}
        if ident in scenarios or len(item["candidates"]) != len(ALL) or set(rows) != set(ALL):
            raise ValueError("Duplicate or incomplete scenario")
        periods = set()
        for config, r in rows.items():
            ref = keyed[ident,config]
            periods.add(ref["quarter"])
            r = r.copy()
            rows[config] = r
            r["stored"] = float(ref["rho_bar"])
            if not all(math.isfinite(r[k]) for k in ("original","gemini","stored","sharpe","return_pp")):
                raise ValueError("Nonfinite candidate")
            if abs(r["original"]-r["stored"]) > .000050000001:
                raise ValueError("Group rounding error")
            for k, label in [("sharpe","sharpe"),("return_pp","total_return")]:
                if not math.isclose(r[k],float(ref[label]),abs_tol=1e-9,rel_tol=0):
                    raise ValueError("Mismatched outcomes")
        if len(periods)!=1 or not re.fullmatch(r"[0-9]{4}Q[1-4]", min(periods)):
            raise ValueError("Inconsistent quarter")
        scenarios[ident] = (min(periods),rows)
    if len(scenarios)*len(ALL)!=len(keyed):
        raise ValueError("Missing scenarios")
    return [scenarios[i] for i in sorted(scenarios)]


def top(scores):
    if not scores or not all(math.isfinite(x) for x in scores.values()):
        raise ValueError("Invalid scores")
    maximum = round(max(scores.values()),10)
    return sorted(k for k,v in scores.items() if round(v,10)==maximum)


def prior_rule(data, quarter, configs):
    """Only previous observed quarters enter. Cold start uses uniform weights."""
    prev = [rows for q,rows in data if q < quarter]
    if not prev:
        return sorted(configs)
    return top({k:mean(r[k]["sharpe"] for r in prev) for k in configs})


def quantile(x,p):
    t=(len(x)-1)*p
    i=int(t)
    return x[i]+(x[math.ceil(t)]-x[i])*(t-i)


def annual(values):
    years=defaultdict(list)
    for q,value in values:
        years[q[:4]].append(value)
    if len(years)!=5:
        raise ValueError("Requires five observed years")
    blocks=[(sum(years[y]),len(years[y])) for y in sorted(years)]
    draws=sorted(sum(t for t,n in s)/sum(n for t,n in s)
                 for s in product(blocks,repeat=5))
    return [quantile(draws,.025),quantile(draws,.975)]


def analyze(data,configs):
    results=defaultdict(list)
    same=changed=0
    for q,rows in data:
        pick={k:top({c:rows[c][k] for c in configs}) for k in ("gemini","original","stored")}
        same+=pick["gemini"]==pick["original"]
        changed+=pick["original"]!=pick["stored"]
        pick["prior"]=prior_rule(data,q,configs)
        for field in ("sharpe","return_pp"):
            base=mean(rows[c][field] for c in configs)
            gain={k:mean(rows[c][field] for c in winners)-base for k,winners in pick.items()}
            for k,g in gain.items():
                results[field+"_"+k].append((q,g))
            for k in ("original","prior"):
                results[field+"_gemini_minus_"+k].append((q,gain["gemini"]-gain[k]))
            for c in configs:
                results[field+"_fixed_"+c].append((q,rows[c][field]-base))
    return dict(n=len(data),same_top=same,rounding_changes=changed,
                mean_gain={k:mean(y for _,y in v) for k,v in results.items()},
                annual_interval={k:annual(v) for k,v in results.items() if "_minus_" in k})


if __name__=="__main__":
    data=panel()
    print(json.dumps({k:analyze(data,v) for k,v in SETS.items()},indent=2,sort_keys=True,allow_nan=False))
