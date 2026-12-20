"""Audit one BLS release and omit each quarter in turn, without new generations."""
from pathlib import Path
import json
import sys
import numpy as np
from selection import panel, weight, interval
from quarter_sensitivity import estimate


def measure(x):
    gains, same = [], []
    for _, g in x.groupby("scenario_id"):
        a, b = weight(g.rho_bar), weight(g.fresh)
        gains.append(a @ g.sharpe - g.sharpe.mean())
        same.append(np.array_equal(a, b))
    return dict(runs=len(x), scenarios=len(gains), same_top=sum(same),
                positive=int(sum(v > 0 for v in gains)), gain=interval(gains),
                within=estimate(x))


def inspect(root, x):
    flagged = set()
    runs = prompts = 0
    for row in x.itertuples():
        path = root / row.run_path
        memo = (path / "shared_context/memo.txt").read_text()
        if "As-of date: 2022-12-31" in memo and "Unemployment: 3.50%" in memo:
            if row.quarter != "2023Q1":
                raise ValueError("Unexpected quarter")
            flagged.add(row.scenario_id)
            runs += 1
            prompts += sum("Unemployment: 3.50%" in p.read_text() for p in
                           (path / "rounds/round_001/proposals").glob("*/prompt.txt"))
    if not flagged or flagged != set(x.loc[x.quarter == "2023Q1", "scenario_id"]):
        raise ValueError("Check 2023Q1 coverage")
    raw = x[["rho_macro", "rho_risk", "rho_technical"]].mean(axis=1)
    return dict(unrounded=measure(x.assign(rho_bar=raw)), flagged_scenarios=len(flagged), flagged_runs=runs, proposal_prompts=prompts,
                omissions={q: measure(x[x.quarter != q]) for q in sorted(x.quarter.unique())})


if __name__ == "__main__":
    from archive_replay import audit
    root = Path(sys.argv[1])
    audit(root)
    print(json.dumps(inspect(root, panel()), indent=2, allow_nan=False))
