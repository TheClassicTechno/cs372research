"""Pair provider evaluations by exact archived prompt, including ties."""
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from selection import interval, weight, panel
from judge_transfer import prepare, evaluate
from gemini_audit import parse, score
from archive_replay import PILLARS
from quarter_sensitivity import estimate


def summarize(folder, root):
    x = panel()
    items = prepare(root, x)
    responses = {}
    tokens = [0, 0]
    for r in map(json.loads, (folder / "judge.jsonl").read_text().splitlines()):
        if not r.get("valid"):
            continue
        if r["key"] in responses:
            raise ValueError("Duplicate rating")
        data = json.loads((folder / f"{r['id']}.json").read_text())
        responses[r["key"]] = parse(data)
        usage = data["usageMetadata"]
        tokens[0] += usage["promptTokenCount"]
        tokens[1] += usage["totalTokenCount"] - usage["promptTokenCount"]
    out = evaluate(x, items, responses)
    out["tokens"] = tokens
    out["estimated_usd"] = (tokens[0] + 4*tokens[1])/1e7
    scores, groups = defaultdict(list), defaultdict(list)
    for key, (run, role, _, _) in items.items():
        orig = json.loads((root/run/"rounds/round_001/CRIT"/role/"response.txt").read_text())
        new = responses[key]
        for p in sorted(PILLARS):
            scores[p].append([orig["pillar_scores"][p],new["pillar_scores"][p]])
        scores["role_score"].append([score(orig), score(new)])
        groups[run].append([score(orig), score(new)])
    for name, pairs in scores.items():
        a,b = np.array(pairs).T
        out[name] = dict(n=len(a), means=[a.mean(),b.mean()], mae=np.abs(a-b).mean(),
                         r=np.corrcoef(a,b)[0,1] if a.std() and b.std() else None)
    x["original"], x["gemini"] = np.array([np.mean(groups[p],axis=0) for p in x.run_path]).T
    out["quarter_check"] = estimate(x.assign(rho_bar=x.gemini))
    out["group_mae"] = (x.original-x.gemini).abs().mean()
    choices = []
    out["selections"] = []
    for _, g in x.groupby("scenario_id"):
        a,b = weight(g.original), weight(g.gemini)
        out["selections"].append(dict(scenario=g.scenario_id.iloc[0],
            candidates=[dict(configuration=f"A{r.ablation_id} {r.condition}",
                             original=r.original,gemini=r.gemini,sharpe=r.sharpe,
                             return_pp=r.total_return,gpt_weight=float(u),gemini_weight=float(v))
                        for r,u,v in zip(g.itertuples(),a,b)]))
        choices.append(dict(quarter=g.quarter.iloc[0], same=bool(np.array_equal(a,b)),
                     overlap=float(np.minimum(a,b).sum()), tie=int(sum(b>0)>1),
                     sharpe=float(b@g.sharpe-g.sharpe.mean()),
                     change=float((b-a)@g.sharpe), ret=float(b@g.total_return-g.total_return.mean()),
                     ret_change=float((b-a)@g.total_return)))
    out["tied"] = sum(v["tie"] for v in choices)
    out["overlap"] = interval([v["overlap"] for v in choices])
    out["same_ci"] = interval([int(v["same"]) for v in choices])
    out["above_uniform"] = sum(v["sharpe"]>0 for v in choices)
    out["return_pp"] = interval([v["ret"] for v in choices])
    out["change_pp"] = interval([v["ret_change"] for v in choices])
    out["quarter_gain"] = interval([np.mean([v["sharpe"] for v in choices if v["quarter"]==q])
                                    for q in sorted(x.quarter.unique())])
    out["omit_2023Q1"] = interval([v["sharpe"] for v in choices if v["quarter"]!="2023Q1"])
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1]), Path(sys.argv[2])),indent=2,allow_nan=False))
