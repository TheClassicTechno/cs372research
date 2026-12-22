"""Audit reference acceptance times and prospective panel integrity."""

import sys, json, hashlib, datetime as dt, itertools
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from fast_data import close, WINDOWS, NY


def aware(s):
    x = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if x.tzinfo is None:
        raise ValueError("naive timestamp")
    return x.astimezone(NY)


def check(raw, seal):
    if hashlib.sha256(raw).hexdigest() != seal["panel"]:
        raise ValueError("digest mismatch")
    payload = json.loads(raw)
    w = payload["window"]
    if tuple(w) != WINDOWS[0]:
        raise ValueError("wrong window")
    a, b, c, d = map(close, w)
    opening = b.replace(hour=9, minute=30)
    sealed = aware(seal["frozen"])
    if not a <= sealed < opening < b < c < d:
        raise ValueError("late freeze")
    # A sealed forecast must already contain both initial ratings and the follow-up.
    initial = aware(payload["frozen"])
    experiment = aware(payload["experiment"]["frozen"])
    if not a <= initial <= experiment <= sealed:
        raise ValueError("Inconsistent forecast timestamps")
    return {
        str(h): sum(
            close(v[1]) < close(u[h]) for u, v in itertools.combinations(WINDOWS, 2)
        )
        for h in [2, 3]
    }


def run(cache):
    paper = Path(__file__).resolve().parents[1] / "icml2027"
    lookup = {
        x["ticker"]: int(x["cik_str"])
        for x in json.loads((cache / "company_tickers.json").read_text()).values()
    }
    lookup["XOM"] = 34088
    lags = []
    for ticker, refs in json.loads((paper / "sec_dates.json").read_text()).items():
        found = defaultdict(list)
        for p in cache.glob(f"CIK{lookup[ticker]:010d}*.json"):
            r = json.loads(p.read_text())
            if "filings" in r:
                r = r["filings"]["recent"]
            for f, d, t in zip(
                r["form"], r["filingDate"], r["acceptanceDateTime"], strict=True
            ):
                if t:
                    found[f, d].append(aware(t))
        for r in refs:
            ts = found[r["form"], r["filed"]]
            assert (
                sorted(t.date().isoformat() for t in ts) == sorted(r["accepted_dates"])
                and ts
            )
            cutoff = close(r["earliest_cutoff"])
            lags.append((cutoff - max(ts)).total_seconds() / 3600)
    return dict(
        references=len(lags),
        min_clock_hours=min(lags),
        too_late={i: sum(t < 24 * i for t in lags) for i in [0, 1, 7, 30]},
        overlap=check(
            (paper / "fast/w1.json").read_bytes(),
            json.loads((paper / "fast/w1_seal.json").read_text()),
        ),
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
