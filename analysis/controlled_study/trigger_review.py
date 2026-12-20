"""Check actual exposure to warnings, allocation changes and quarter sensitivity."""
import json
import sys
from pathlib import Path
import numpy as np
import yaml
from controlled import A, G, ROOT, conditions, panel, js, meanpair
from summarize import score, stat


def turnover(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) / 2


def review(folder, model):
    rows = {}
    for name, _ in panel():
        data = json.loads((folder / f"debaterecord-{model}-{name}.json").read_text())
        if (data["scenario"], data["model"]) != (name, model):
            raise ValueError("Wrong cell")
        q = yaml.safe_load((ROOT / f"config/scenarios/baseline_sweep/{name}.yaml").read_text())["invest_quarter"]
        d = data["enriched_intense"]
        initial, revised = js(*d["proposal"]), js(*d["revision"])
        flag = conditions("both", initial, revised)["nudge"]
        if flag != conditions("both", d["initial_js"], d["revised_js"])["nudge"]:
            raise ValueError("Reconstructed trigger differs")
        gap = score(d["both"], q) - score(d["cap"], q)
        distance = turnover(meanpair(d["both"]), meanpair(d["cap"]))
        rows[name] = (q, flag, gap, distance)
    return rows


def summarize(rows):
    result = {}
    for flag in (True, False):
        cells = [(q, gap, dist) for q, fired, gap, dist in rows.values() if fired == flag]
        result[str(flag)] = dict(n=len(cells), quarters=len({q for q, _, _ in cells}),
                                 changed=sum(d > 1e-10 for _, _, d in cells),
                                 mean_distance=float(np.mean([d for _, _, d in cells])) if cells else None)
    kept = [(g, f) for q, f, g, _ in rows.values() if q != '2023Q1']
    result["omit_2023Q1"] = dict(n=len(kept), fired=sum(f for _, f in kept),
                                 both_minus_cap=stat([g for g, _ in kept]))
    return result


if __name__ == "__main__":
    data = {m: review(Path(sys.argv[1]), m) for m in (A, G)}
    out = {m: summarize(r) for m, r in data.items()}
    out["shared_trigger_scenarios"] = sum(data[A][s][1] and data[G][s][1] for s in data[A])
    print(json.dumps(out, indent=2, allow_nan=False))
