"""Replay the prespecified panel from private draws. No provider calls."""
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from controlled import A,G,ARMS,ROOT,conditions,respects_limit,panel,js,meanpair,yaml
from summarize import score


def ci(x):
    v = np.asarray(x)
    draws = np.random.default_rng(20261219).choice(v,(10000,len(v))).mean(axis=1)
    return [float(v.mean()), *np.percentile(draws,[2.5,97.5]).tolist()]


def distance(a,b):
    u,v = meanpair(a),meanpair(b)
    return sum(abs(u.get(k,0)-v.get(k,0)) for k in u.keys()|v.keys())/2


def contrasts(y):
    return dict(primary=y["both"]-y["cap"], warning=y["trigger"]-y["neutral"],
                limit=y["cap"]-y["neutral"], duplicate=y["cap2"]-y["cap"],
                interaction=y["both"]-y["cap"]-y["trigger"]+y["neutral"])


def analyze(folder, model):
    rows = []
    quarters = {}
    sequences = defaultdict(set)
    for s,_ in panel():
        q = yaml.safe_load((ROOT/"config/scenarios/baseline_sweep"/(s+".yaml")).read_text())["invest_quarter"]
        quarters[s] = q
        for rep in range(1,6):
            d = json.loads((folder/f"rep{rep}/debaterecord-{model}-{s}.json").read_text())
            if (d["replicate"],d["scenario"],d["model"])!=(rep,s,model):
                raise ValueError("Identity mismatch")
            r = d["enriched_intense"]
            sequences[s].add(json.dumps([r[k] for k in ("proposal","revision",*ARMS,"cap2")],sort_keys=True))
            p,t = js(*r["proposal"]), js(*r["revision"])
            if not np.allclose([p,t],[r["initial_js"],r["revised_js"]],rtol=0,atol=1e-12):
                raise ValueError("Divergence mismatch")
            fired = conditions("both",r["initial_js"],r["revised_js"])["nudge"]
            y = {}
            for k in (*ARMS,"cap2"):
                if len(r[k])!=2 or [respects_limit(x,z) for x,z in zip(r["proposal"],r[k])] != r[k+"_adherence"]:
                    raise ValueError("Invalid response")
                y[k] = score(r[k],q)
            rows.append(dict(s=s,q=q,fired=fired,**contrasts(y),
                change=distance(r["both"],r["cap"]), noise=distance(r["cap2"],r["cap"]),
                **{k:sum(r[k+"_adherence"]) for k in ["cap","both","cap2"]}))
    if len(quarters)!=35 or len(rows)!=175:
        raise ValueError("Incomplete panel")
    def average(records,k):
        return float(np.mean([x[k] for x in records]))
    out = dict(distinct_sequences={s:len(v) for s,v in sequences.items()})
    for k in ["primary","warning","limit","duplicate","interaction"]:
        v = {s:average([x for x in rows if x["s"]==s],k) for s in quarters}
        groups = defaultdict(list)
        for s,delta in v.items():
            groups[quarters[s]].append(delta)
        out[k] = dict(scenario=ci(list(v.values())),quarter=ci([np.mean(a) for a in groups.values()]))
    for fired in [True,False]:
        a = [x for x in rows if x["fired"]==fired]
        out[str(fired)] = dict(cells=len(a),scenarios=len({x["s"] for x in a}),quarters=len({x["q"] for x in a}),
            **{k:average(a,k) for k in ["change","noise","primary","duplicate"] if a},
            **{k+"_count":sum(x[k]>1e-10 for x in a) for k in ["change","noise"]})
    out["adherent"] = {k:sum(x[k] for x in rows) for k in ["both","cap","cap2"]}
    return out


if __name__=="__main__":
    print(json.dumps({m:analyze(Path(sys.argv[1]),m) for m in (A,G)},indent=2,allow_nan=False))
