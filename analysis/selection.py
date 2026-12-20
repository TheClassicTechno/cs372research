"""Post hoc choice among the six archived portfolios. No new model calls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
KEY = ["scenario_id", "ablation_id", "condition"]


def panel():
    a = pd.read_csv(BASE / "rq1/per_run_results.csv")
    b = pd.read_csv(BASE / "task1_camera_ready/results/per_run_results_fresh.csv")
    b = b.rename(columns={"scenario": KEY[0], "ablation": KEY[1], "rho_bar": "fresh"})
    x = a.merge(b, on=KEY, validate="one_to_one", suffixes=("", "_new"))
    if len(a) != len(b) or len(a) != 210 or len(x) != len(a):
        raise ValueError("unmatched runs")
    for old, new in [("rho_bar", "historical_rho_bar"), ("sharpe", "sharpe_new"),
                     ("total_return", "total_return_new")]:
        np.testing.assert_allclose(x[old], x[new], rtol=0, atol=1e-10)
    if not (x.run_path == x.path).all():
        raise ValueError("run mismatch")
    return x.sort_values(KEY)


def weight(scores):
    scores = np.asarray(scores).round(10)
    if not np.isfinite(scores).all():
        raise ValueError("invalid score")
    best = scores == scores.max()
    return best / best.sum()


def interval(values):
    v = np.asarray(values)
    rng = np.random.default_rng(20261219)
    draws = rng.choice(v, (10000, len(v))).mean(axis=1)
    return [v.mean(), *np.percentile(draws, [2.5, 97.5])]


def analyze(x):
    cells = pd.MultiIndex.from_product([[7, 8, 10], ["baseline", "treatment"]])
    rows = []
    for _, group in x.groupby("scenario_id"):
        g = group.set_index(KEY[1:]).sort_index()
        if not g.index.equals(cells) or g.quarter.nunique() != 1:
            raise ValueError("incomplete scenario")
        a, b = weight(g.rho_bar), weight(g.fresh)
        row = dict(quarter=g.quarter.iloc[0], tied=sum(a > 0) > 1,
                   same=np.array_equal(a, b),
                   same_at_four=np.array_equal(a, weight(g.fresh.round(4))),
                   overlap=np.minimum(a, b).sum())
        for outcome in ("sharpe", "total_return"):
            v = g[outcome].to_numpy()
            if not np.isfinite(v).all():
                raise ValueError("invalid outcome")
            row[outcome] = a @ v - v.mean()
            row["fresh_" + outcome] = b @ v - v.mean()
            for j in (7, 8, 10):
                row[str(j) + "_" + outcome] = g.loc[(j,"treatment"),outcome] - g.loc[(j,"baseline"),outcome]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df) != 35 or df.quarter.nunique() != 12:
        raise ValueError("wrong panel")
    return dict(ties=int(df.tied.sum()), same=int(df.same.sum()),
                same_at_four=int(df.same_at_four.sum()), positive=int((df.sharpe > 0).sum()),
                by_scenario={k: interval(df[k]) for k in df.columns[4:]},
                by_quarter={k: interval(df.groupby("quarter")[k].mean()) for k in ("sharpe", "fresh_sharpe", "total_return", "fresh_total_return")})


if __name__ == "__main__":
    print(json.dumps(analyze(panel()), indent=2))
