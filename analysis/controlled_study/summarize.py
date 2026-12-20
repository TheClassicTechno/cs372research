import json, glob, collections, itertools
from pathlib import Path
import numpy as np
from controlled import ROOT, meanpair, conditions, ARMS, A, G, panel, yaml


def score(pair, quarter):
    alloc = meanpair(pair)
    prices = []
    calendar = None
    for k, v in sorted(alloc.items()):
        if k == "_CASH_" or not v:
            continue
        path = (
            ROOT
            / "data-pipeline/daily_prices/data"
            / k
            / (quarter[:4] + "_" + quarter[4:] + ".json")
        )
        data = json.loads(path.read_text())["daily_close"]
        dates = [x["date"] for x in data]
        if calendar is None:
            calendar = dates
        if dates != calendar or dates != sorted(set(dates)):
            raise ValueError("alignment")
        p = np.array([x["close"] for x in data])
        if not (p > 0).all():
            raise ValueError("price")
        prices.append(v * p / p[0])
    curve = sum(prices) + alloc.get("_CASH_", 0)
    r = np.diff(curve) / curve[:-1]
    if not np.isfinite(r).all() or np.std(r) == 0:
        raise ValueError("returns")
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(252))


def stat(x):
    x = np.array(x)
    rng = np.random.default_rng(20261218)
    return [
        len(x),
        float(x.mean()),
        *np.percentile(
            rng.choice(x, (10000, len(x))).mean(axis=1), [2.5, 97.5]
        ).tolist(),
    ]


def main():
    out = {}
    ratings = {(s, m): scores for s, m, scores in json.load(open("ratings.json"))}
    for model in [A, G]:
        counts = collections.Counter()
        rows = []
        for name, t in panel():
            file = Path("debaterecord-" + model + "-" + name + ".json")
            if not file.exists():
                continue
            d = json.loads(file.read_text())
            q = yaml.safe_load(
                (
                    ROOT / "config/scenarios/baseline_sweep" / (name + ".yaml")
                ).read_text()
            )["invest_quarter"]
            r = d["enriched_intense"]
            row = {"quarter": q}
            for key in ("standard", "enriched_intense", *ARMS):
                pair = r.get(key) if key in ARMS else d[key].get("revision")
                if not pair:
                    continue
                if key in ARMS:
                    counts[key] += sum(r[key + "_adherence"])
                row[key] = score(pair, q)
            if "initial_js" in r:
                counts["fires"] += conditions("both", r["initial_js"], r["revised_js"])[
                    "nudge"
                ]
            rr = ratings.get((name, model), {})
            if len(rr) == 2:
                row["rating"] = float(
                    np.mean(rr["enriched_intense"]) - np.mean(rr["standard"])
                )
            rows.append(row)
        res = {"counts": dict(counts)}
        for a, b in [
            ("enriched_intense", "standard"),
            ("both", "cap"),
            ("trigger", "neutral"),
            ("cap", "neutral"),
        ]:
            vals = [r[a] - r[b] for r in rows if a in r and b in r]
            res[a + "-" + b] = stat(vals) if len(vals) == 35 else len(vals)
        vals = [r["rating"] for r in rows if "rating" in r]
        res["rating"] = stat(vals) if vals else 0
        if len(rows) == 35 and all(all(k in r for k in ARMS) for r in rows):
            groups = collections.defaultdict(list)
            for r in rows:
                groups[r["quarter"]].append(r["both"] - r["cap"])
            res["quarter"] = stat([np.mean(v) for v in groups.values()])
            arr = np.array([[r[k] for k in ARMS] for r in rows])
            n, c, t, b = arr.T
            secondary = np.array([t - n, c - n, b - c - t + n])
            rng = np.random.default_rng(20261218)
            sim = secondary @ rng.choice([-1, 1], (35, 10000))
            p = (
                1
                + (np.abs(sim) >= np.abs(secondary.sum(axis=1)[:, None]) - 1e-12).sum(
                    axis=1
                )
            ) / 10001
            idx = p.argsort()
            adj = np.maximum.accumulate(p[idx] * [3, 2, 1]).clip(0, 1)
            res["holm"] = adj[idx.argsort()].tolist()
            res["interaction"] = stat(secondary[-1])
        groups = collections.defaultdict(list)
        for row in rows:
            if "standard" in row and "enriched_intense" in row:
                groups[row["quarter"]].append(row["enriched_intense"] - row["standard"])
        res["profile_quarter"] = stat([np.mean(vals) for vals in groups.values()])
        out[model] = res
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
