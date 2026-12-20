"""Retrospective sensitivity to whole calendar periods. No prospective inputs."""

import csv
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]


def weights(scores):
    s = np.round(scores, 10)
    if not np.isfinite(s).all():
        raise ValueError("Missing rating")
    top = s == s.max()
    return top / top.sum()


def blocks(q, width):
    if 4 % width:
        raise ValueError("Use calendar partitions")
    return [
        year + "-" + str((int(part) - 1) // width)
        for year, part in (v.split("Q") for v in q)
    ]


def sensitivity(values, labels):
    names = sorted(set(labels))
    if len(names) < 2:
        raise ValueError("Need multiple blocks")
    totals = np.array([values[np.array(labels) == b].sum(axis=0) for b in names])
    counts = np.array([labels.count(b) for b in names])
    idx = np.random.default_rng(20261219).integers(len(names), size=(20000, len(names)))
    boot = totals[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None]
    return dict(
        blocks=len(names),
        intervals=np.quantile(boot, [0.025, 0.975], axis=0).T.tolist(),
        omit={
            b: ((totals.sum(0) - s) / (len(values) - n)).tolist()
            for b, s, n in zip(names, totals, counts)
        },
    )


def run(archive=None):
    if archive:
        import sys

        sys.path.insert(0, str(R / "analysis"))
        import archive_replay

        archive_replay.audit(archive)
    rounded_disagreements = 0
    with (R / "analysis/rq1/per_run_results.csv").open() as f:
        rows = list(csv.DictReader(f))
    raw = {
        (r["scenario_id"], "A" + r["ablation_id"] + " " + r["condition"]): r
        for r in rows
    }
    if len(raw) != 210 or len(rows) != 210:
        raise ValueError("Expected 210 unique records")
    data = json.loads((R / "icml2027/gemini_results.json").read_text())
    seen = set()
    periods = []
    contrasts = []
    for case in data["selections"]:
        candidates = case["candidates"]
        if len(candidates) != 6:
            raise ValueError("Incomplete comparison")
        quarters = set()
        for c in candidates:
            key = case["scenario"], c["configuration"]
            if key in seen:
                raise ValueError("Duplicate")
            seen.add(key)
            r = raw[key]
            quarters.add(r["quarter"])
            if archive:
                records = list(
                    (archive / r["run_path"] / "rounds/round_001/CRIT").glob(
                        "*/response.txt"
                    )
                )
                scores = [
                    archive_replay.score(json.loads(f.read_text())) for f in records
                ]
                np.testing.assert_allclose(
                    np.mean(scores), c["original"], rtol=0, atol=1e-12
                )
            # The panel stores rounded scores. Selection uses the unrounded four-pillar means.
            if abs(c["original"] - float(r["rho_bar"])) > 0.000050000001:
                raise ValueError("Score discrepancy beyond four-place rounding")
            np.testing.assert_allclose(
                [c["sharpe"], c["return_pp"]],
                [float(r[k]) for k in ("sharpe", "total_return")],
                atol=1e-9,
                rtol=0,
            )
        if len(quarters) != 1:
            raise ValueError("Quarter mismatch")
        periods.append(quarters.pop())

        def vector(k):
            return np.array([c[k] for c in candidates])

        g, m = weights(vector("original")), weights(vector("gemini"))
        np.testing.assert_allclose(
            [g, m], [vector("gpt_weight"), vector("gemini_weight")]
        )
        rounded = [
            float(raw[case["scenario"], c["configuration"]]["rho_bar"])
            for c in candidates
        ]
        rounded_disagreements += int(not np.array_equal(g, weights(rounded)))
        contrasts.append(
            [
                float(w @ vector(k))
                for k in ("sharpe", "return_pp")
                for w in (g - 1 / 6, m - 1 / 6, m - g)
            ]
        )
    if seen != raw.keys() or len(set(periods)) != 12:
        raise ValueError("Missing data")
    v = np.array(contrasts)
    np.testing.assert_allclose(
        v.mean(0)[[1, 2, 4, 5]],
        [data[k][0] for k in ("gain", "gain_change", "return_pp", "change_pp")],
    )
    return dict(
        rounding_changes=rounded_disagreements,
        columns=[
            k + "_" + name
            for k in ("sharpe", "return_pp")
            for name in (
                "GPT_minus_uniform",
                "Gemini_minus_uniform",
                "Gemini_minus_GPT",
            )
        ],
        scenario_average=v.mean(0).tolist(),
        equal_period_average=np.mean(
            [v[np.array(periods) == q].mean(0) for q in sorted(set(periods))], 0
        ).tolist(),
        quarter=sensitivity(v, periods),
        half_year=sensitivity(v, blocks(periods, 2)),
        year=sensitivity(v, blocks(periods, 4)),
    )


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            run(Path(sys.argv[1]) if len(sys.argv) > 1 else None),
            indent=2,
            allow_nan=False,
        )
    )
