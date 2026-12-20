"""Offline preparation and analysis. No provider calls. Keep messages private."""
import hashlib
import json
import re
from pathlib import Path
import sys
import numpy as np
from archive_replay import audit, score
from selection import panel, weight, interval

SENSITIVE = re.compile(r"(?<!\w)/(?:Users|home)/|[\w.+-]+@[\w.-]+\.[a-z]{2,}|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|daily_metrics_|historical_rho_bar|=== USER PROMPT ===", re.I)


def split(text):
    header = "=== SYSTEM PROMPT ===\n"
    marker = "\n=== USER PROMPT ===\n"
    if not text.startswith(header) or text.count(marker) != 1:
        raise ValueError("Unexpected message format")
    system, user = text[len(header):].split(marker)
    if not system.strip() or not user.strip() or SENSITIVE.search(system + "\n" + user):
        raise ValueError("Inspect message locally before processing")
    return system.strip(), user.strip()


def prepare(root, x):
    audit(root)
    rows = {}
    for run in x.itertuples():
        for role in ("macro", "technical", "risk"):
            if role == "risk" and run.ablation_id != 8:
                continue
            p = root / run.run_path / "rounds/round_001/CRIT" / role / "prompt.txt"
            if not p.resolve().is_relative_to(root.resolve()):
                raise ValueError("Path outside archive")
            system, user = split(p.read_text())
            key = hashlib.sha256(json.dumps([run.run_path, role, system, user]).encode()).hexdigest()
            rows[key] = (run.run_path, role, system, user)
    if len(rows) != 490:
        raise ValueError("Missing or duplicate items")
    return rows


def evaluate(x, items, responses):
    if set(responses) != set(items):
        raise ValueError("Require all and only assigned items")
    by_run = {}
    for k, (run, role, _, _) in items.items():
        by_run.setdefault(run, {})[role] = score(responses[k])
    x = x.copy()
    # Compare like precision. Archived group scores rounded two equal means
    # in opposite directions in one scenario.
    x["original"] = x[["rho_macro", "rho_risk", "rho_technical"]].mean(axis=1)
    x["other"] = [np.mean(list(by_run[p].values())) for p in x.run_path]
    residual = x[["other", "sharpe"]] - x.groupby("scenario_id")[["other", "sharpe"]].transform("mean")
    changes, same, gains = [], [], []
    for _, g in x.groupby("scenario_id"):
        old, new = weight(g.original), weight(g.other)
        same.append(np.array_equal(old, new))
        changes.append((new - old) @ g.sharpe)
        gains.append(new @ g.sharpe - g.sharpe.mean())
    return dict(same_top=sum(same), scenarios=len(same),
                agreement_r=x.other.corr(x.original),
                within_sharpe_r=residual.other.corr(residual.sharpe),
                gain=interval(gains), gain_change=interval(changes))


if __name__ == "__main__":
    x = panel()
    items = prepare(Path(sys.argv[1]), x)
    sizes = [len((s + u).encode()) for _, _, s, u in items.values()]
    result = dict(items=len(items), runs=len(x), unique_systems=len({r[2] for r in items.values()}),
                  max_input_bytes=max(sizes), summed_input_bytes=sum(sizes))
    if len(sys.argv) == 3:
        result["comparison"] = evaluate(x, items, json.loads(Path(sys.argv[2]).read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
