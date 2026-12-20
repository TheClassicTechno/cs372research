"""Read the final private records locally. No generation or external requests."""
import json
from pathlib import Path
import numpy as np
import yaml
from summarize import ROOT, conditions, A, G, panel, score, stat


def diagnostic(rows):
    if len(rows) != 35 or not np.isfinite(rows).all():
        raise ValueError("expected 35 finite rows")
    return dict(neutral_minus_first=stat([x[2] for x in rows]),
                combined_minus_cap_by_trigger={
                    str(f): [len(vals), float(np.mean(vals))] if vals else [0, None]
                    for f in (True, False)
                    for vals in [[v for a, v, _ in rows if a == f]]})


def analyze(model):
    rows = []
    for name, _ in panel():
        r = json.loads(Path(f"debaterecord-{model}-{name}.json").read_text())["enriched_intense"]
        config = ROOT / "config/scenarios/baseline_sweep" / (name + ".yaml")
        q = yaml.safe_load(config.read_text())["invest_quarter"]
        fire = conditions("both", r["initial_js"], r["revised_js"])["nudge"]
        rows.append((fire, score(r["both"], q) - score(r["cap"], q),
                     score(r["neutral"], q) - score(r["revision"], q)))
    return diagnostic(rows)


if __name__ == "__main__":
    print(json.dumps({m: analyze(m) for m in (A, G)}, indent=2))
