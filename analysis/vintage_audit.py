"""Compare printed macro values to public ALFRED vintages at each memo cutoff."""
import csv
import hashlib
import io
import json
from datetime import date
from pathlib import Path
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import requests
from archive_replay import audit

SERIES = {"UNEMP": "UNRATE", "CPI": "CPIAUCSL", "CORE": "CPILFESL", "INDPRO": "INDPRO"}
URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"


def parse(data, series, cutoff):
    reader = csv.reader(io.StringIO(data))
    if next(reader) != ["observation_date", series + "_" + cutoff.replace("-", "")]:
        raise ValueError("Wrong vintage")
    points = {d: float(x) for d, x in reader if d <= cutoff and x not in ("", ".")}
    d = max(points)
    val = points[d]
    if series in ("CPIAUCSL", "CPILFESL"):
        prior = str(int(d[:4]) - 1) + d[4:]
        val = 100 * (val / points[prior] - 1)
    return d, round(val, 2)


def obtain(args):
    cache, series, cutoff = args
    p = cache / f"{series}_{cutoff}.csv"
    if not p.exists():
        time.sleep(.6)
        r = requests.get(URL, params={"id": series, "vintage_date": cutoff}, timeout=45)
        r.raise_for_status()
        parse(r.text, series, cutoff)
        p.write_bytes(r.content)
    return parse(p.read_text(), series, cutoff)


def run(root, cache):
    audit(root)
    cache.mkdir(parents=True, exist_ok=True)
    records = {}
    manifest = json.loads((root / "PACKAGE_MANIFEST.json").read_text())
    for row in manifest["runs"]:
        memo = (root / row["path"] / "shared_context/memo.txt").read_text()
        cutoff = re.search(r"As-of date: ([0-9-]+)", memo)[1]
        date.fromisoformat(cutoff)
        stats = {name: float(re.search(r"\[L1-"+name+r"\][^\n]*?:\s*([\d.]+)", memo)[1])
                 for name in SERIES}
        item = records.setdefault(cutoff, dict(memo=stats, runs=0, filings=0, post_cutoff=0))
        if item["memo"] != stats:
            raise ValueError("Different memo fields")
        item["runs"] += 1
        dates = re.findall(r"filed (\d{4}-\d{2}-\d{2})", memo)
        item["filings"] += len(dates)
        item["post_cutoff"] += sum(d > cutoff for d in dates)
    if len(records) != 12:
        raise ValueError("Incomplete archive")
    jobs = [(cache, series, cutoff) for cutoff in sorted(records) for series in SERIES.values()]
    with ThreadPoolExecutor(3) as pool:
        for (_, series, cutoff), (d, val) in zip(jobs, pool.map(obtain, jobs)):
            item = records[cutoff]
            key = next(k for k in SERIES if SERIES[k] == series)
            item.setdefault("available", {})[key] = dict(month=d, value=val,
                mismatch=val != item["memo"][key],
                sha256=hashlib.sha256((cache / f"{series}_{cutoff}.csv").read_bytes()).hexdigest())
    return records


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True))
