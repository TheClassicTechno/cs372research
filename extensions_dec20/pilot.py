import csv, json, hashlib, statistics, datetime as dt
from collections import defaultdict
from pathlib import Path
import os

root = Path(__file__).resolve().parents[1]


def read(f):
    return json.loads(Path(f).read_text())


def rows(f):
    with Path(f).open() as stream:
        return list(csv.DictReader(stream))


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def quarter(d):
    x = dt.date.fromisoformat(d) + dt.timedelta(days=1)
    return f"{x.year}Q{(x.month - 1) // 3 + 1}"


def verify_freeze(panel, seal):
    """Check the schedule and digest without reading subsequent prices."""
    from zoneinfo import ZoneInfo

    window = read(panel)["window"]
    if window != ["2026-12-18", "2026-12-21", "2026-12-23", "2026-12-29"]:
        raise ValueError("Unexpected W1 schedule")
    if sha(panel) != seal["panel"]:
        raise ValueError("Panel changed")
    frozen = dt.datetime.fromisoformat(seal["frozen"])
    if frozen.tzinfo is None:
        raise ValueError("Missing time zone")
    ny = ZoneInfo("America/New_York")
    if (
        not dt.datetime(2026, 12, 18, 16, tzinfo=ny)
        <= frozen
        < dt.datetime(2026, 12, 21, 9, 30, tzinfo=ny)
    ):
        raise ValueError("Outside freeze period")


def finance():
    d = root / "icml2027"
    v = read(d / "vintage_audit.json")
    table = {}
    for date, row in v.items():
        changes = []
        for k, series in dict(
            CORE="CPILFESL", CPI="CPIAUCSL", UNEMP="UNRATE", INDPRO="INDPRO"
        ).items():
            f = Path(os.environ["VINTAGES"]) / f"{series}_{date}.csv"
            assert sha(f) == row["available"][k]["sha256"]
            a = {
                r["observation_date"]: float(r[series + "_" + date.replace("-", "")])
                for r in rows(f)
                if r["observation_date"] <= date
                and list(r.values())[1] not in ("", ".")
            }
            last = max(a)
            val = a[last]
            if k in ("CORE", "CPI"):
                val = 100 * (val / a[str(int(last[:4]) - 1) + last[4:]] - 1)
            assert round(val, 2) == row["available"][k]["value"]
            if round(val, 2) != row["memo"][k]:
                changes.append(k)
        table[quarter(date)] = changes
    scenario = {
        r["scenario_id"]: r["quarter"]
        for r in rows(d.parent / "analysis/rq1/per_run_results.csv")
    }
    assert set(scenario.values()) == set(table) and len(scenario) == 35
    groups = defaultdict(list)
    years = defaultdict(list)
    for case in read(d / "gemini_results.json")["selections"]:
        q = scenario[case["scenario"]]
        c = case["candidates"]

        def select(j):
            top = max(round(x[j], 10) for x in c)
            return statistics.mean(x["sharpe"] for x in c if round(x[j], 10) == top)

        delta = select("gemini") - select("original")
        groups["all"].append(delta)
        if q != "2023Q1":
            groups["omit_2023Q1"].append(delta)
            years[q[:4]].append(delta)
        if "UNEMP" not in table[q]:
            groups["unemployment_match"].append(delta)
        if not table[q]:
            groups["all_four_match"].append(delta)
    import numpy as np

    keys = sorted(years)
    counts = np.array([len(years[k]) for k in keys])
    sums = np.array([sum(years[k]) for k in keys])
    samples = np.random.default_rng(20261219).integers(
        len(keys), size=(20000, len(keys))
    )
    draws = sums[samples].sum(1) / counts[samples].sum(1)
    seal = read(d / "fast/w1_seal.json")
    verify_freeze(d / "fast/w1.json", seal)
    return dict(
        omit_year_ci=np.quantile(draws, [0.025, 0.975]).tolist(),
        years={k: len(years[k]) for k in keys},
        differences=table,
        counts=sum(map(len, table.values())),
        w1_panel_hash_matches=True,
        selection={
            k: [len(groups[k]), statistics.mean(groups[k]) if groups[k] else None]
            for k in ("all", "omit_2023Q1", "unemployment_match", "all_four_match")
        },
    )


if __name__ == "__main__":
    print(json.dumps(finance(), indent=2, allow_nan=False))
