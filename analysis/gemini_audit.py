"""Resumable single-writer CRIT evaluation. Only send the two prompt strings."""
import fcntl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import requests
from judge_transfer import prepare, panel, score

MODEL = "gemini-2.5-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
LIMIT = 3_000_000  # microdollars


def request_body(system, user):
    return {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 2048,
                                 "responseMimeType": "application/json"}}


def parse(data):
    if data["modelVersion"] != MODEL:
        raise ValueError("unexpected model")
    msg = data["candidates"][0]
    if msg["finishReason"] != "STOP":
        raise ValueError("unfinished")
    record = json.loads("".join(p["text"] for p in msg["content"]["parts"] if not p.get("thought")))
    score(record)
    return record


def charged(usage):
    n = usage["promptTokenCount"]
    m = usage["totalTokenCount"] - n
    if n <= 0 or m < 0:
        raise ValueError("invalid accounting")
    return (n + 4*m + 9)//10


def main(folder, count):
    os.umask(0o077)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use private output outside Git")
    items = prepare(Path(os.environ["DEBATE_ARCHIVE"]), panel())
    ledger = folder / "judge.jsonl"
    with ledger.open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file.seek(0)
        records = [json.loads(r) for r in file]
        costs = {r["id"]: r["micro"] for r in records}
        done = {r["key"] for r in records if r.get("valid")}
        def record(row):
            file.write(json.dumps(row)+"\n")
            file.flush()
            os.fsync(file.fileno())
            costs[row["id"]] = row["micro"]
        mutex = threading.Lock()
        stop = threading.Event()
        def work(entry):
            if stop.is_set():
                return
            key, (_, _, system, user) = entry
            body = request_body(system, user)
            reserve = (len(json.dumps(body).encode()) + 4000 + 4*2048 + 9)//10
            with mutex:
                if sum(costs.values()) + reserve > LIMIT:
                    raise SystemExit("budget exhausted")
                uid = len(costs)
                record(dict(id=uid,key=key,micro=reserve))
            for delay in (25, 45, 60, 90, 120, None):
                response = requests.post(URL, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                                     json=body, timeout=100, allow_redirects=False)
                if response.status_code != 429 or delay is None:
                    break
                print("rate limit, pausing", delay, flush=True)
                time.sleep(delay)
            if response.status_code != 200:
                raise SystemExit(f"HTTP {response.status_code}")
            data = response.json()
            cost = charged(data["usageMetadata"])
            (folder / f"{uid}.json").write_text(json.dumps(data))
            valid = False
            try:
                parse(data)
                valid = True
            finally:
                with mutex:
                    record(dict(id=uid,key=key,micro=cost,valid=valid))
            if cost > reserve:
                raise SystemExit("price estimate exceeded")
            with mutex:
                done.add(key)
                if len(done)%25 == 0 or len(done)==count:
                    print(len(done),sum(costs.values())/1e6,flush=True)



        def safe(entry):
            try:
                work(entry)
            except BaseException:
                stop.set()
                raise
        pending = [item for item in sorted(items.items()) if item[0] not in done]
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(safe, pending[:max(0,count-len(done))]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
