"""Enriched only, five independent call sets per scenario and provider."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
from controlled import run, panel, A, G, ARMS
from guarded import ROOT


def execute(job):
    case, rep = job
    _, s, _, model = case
    path = ROOT / f"rep{rep}/debaterecord-{model}-{s}.json"
    if not path.exists():
        run(case, replicate=rep, out_dir=ROOT, matched=True)
    obj = json.loads(path.read_text())
    if (obj["replicate"], obj["model"], obj["scenario"]) != (rep, model, s):
        raise ValueError("identity")
    r = obj["enriched_intense"]
    return all(k in r for k in (*ARMS, "cap2"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cells", type=int, default=350)
    args = parser.parse_args()
    if ROOT.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Private directory required")
    with (ROOT / "study.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases = list(panel())
        jobs = [((i, s, t, m), rep) for rep in range(1, 6)
                for i, (s, t) in enumerate(cases) for m in (G, A)]
        with ThreadPoolExecutor(args.workers) as pool:
            for n, ok in enumerate(pool.map(execute, jobs[:args.cells]), 1):
                if not ok:
                    print("incomplete", n, flush=True)
                if n % 20 == 0:
                    print("checked", n, flush=True)
