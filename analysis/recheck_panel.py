"""Independent exact-decimal rank and filing check against original run folders."""
from collections import defaultdict
from pathlib import Path
from decimal import Decimal
from statistics import mean
import hashlib
import json
import re
import sys


def verify(root, folder):
    edgar = Path(__file__).resolve().parents[1]/"data-pipeline/EDGAR"
    catalog = set()
    for file in (edgar/"finished_summaries").glob("*/*/*.json"):
        f = json.loads(file.read_text())
        catalog.add((f["ticker"],f["form"],f["filing_date"]))
    snapshot = {(x["form"],x["filing_date"]) for x in json.loads((edgar/"snapshots/AAPL_snapshot.json").read_text())["filings"]}
    ratings = {}
    for record in map(json.loads,(folder/"judge.jsonl").read_text().splitlines()):
        if record.get("valid"):
            data = json.loads((folder/(str(record["id"])+".json")).read_text())
            parts = data["candidates"][0]["content"]["parts"]
            ratings[record["key"]] = json.loads("".join(p["text"] for p in parts if not p.get("thought")),parse_float=Decimal)
    groups = defaultdict(list)
    filings = set()
    for run in json.loads((root/"PACKAGE_MANIFEST.json").read_text())["runs"]:
        path = root/run["path"]
        memo = (path/"shared_context/memo.txt").read_text()
        for block in re.split(r"(?m)^TICKER: ",memo)[1:]:
            for form,d in re.findall(r"Filing Evidence \(([^,]+), filed ([0-9-]+)",block):
                filings.add((block.split()[0],form,d))
        pair = [[],[]]
        for file in (path/"rounds/round_001/CRIT").glob("*/prompt.txt"):
            msgs = [s.strip() for s in file.read_text().removeprefix("=== SYSTEM PROMPT ===").split("=== USER PROMPT ===")]
            key = hashlib.sha256(json.dumps([run["path"],file.parent.name,*msgs]).encode()).hexdigest()
            original = json.loads(file.with_name("response.txt").read_text(),parse_float=Decimal)
            for a,obj in zip(pair,[original,ratings.pop(key)]):
                a.extend(obj["pillar_scores"].values())
        groups[run["scenario"]].append((mean(pair[0]),mean(pair[1]),run["sharpe"]))
    if ratings or len(groups)!=35 or any(len(g)!=6 for g in groups.values()):
        raise ValueError("Incomplete panel")
    choices = []
    gains = []
    for rows in groups.values():
        top = [{j for j,r in enumerate(rows) if r[i]==max(x[i] for x in rows)} for i in [0,1]]
        choices.append(top)
        gains.append([mean(rows[j][2] for j in t)-mean(r[2] for r in rows) for t in top])
    apple = {(f,d) for k,f,d in filings if k=="AAPL"}
    return dict(same=sum(a==b for a,b in choices),ties=[sum(len(t[i])>1 for t in choices) for i in [0,1]],
                gains=list(map(mean,zip(*gains))),wins=[sum(x>0 for x in v) for v in zip(*gains)],
                unique=len(filings),matched=len(filings & catalog),apple=len(apple),snapshot=len(apple & snapshot))


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
