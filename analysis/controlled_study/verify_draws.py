"""Check ledger completeness and duplicate inputs without disclosing private prompts."""
import json
import sys
from collections import Counter
from pathlib import Path
from controlled import A,G,ARMS,ROLES,panel


def verify(folder):
    records = {x["id"]:x for x in map(json.loads,(folder/"usage.jsonl").read_text().splitlines())}
    if any(x["status"] not in ("settled","rate_limited") for x in records.values()):
        raise ValueError("Outstanding reservations")
    requests = {}
    for path in folder.glob("*.json"):
        tag,model,prompt,_ = json.loads(path.read_text())
        if (model,tag) in requests:
            raise ValueError("Duplicate cache key")
        requests[model,tag]=prompt
    counts=Counter((x["model"],x["tag"]) for x in records.values() if x["status"]=="settled")
    if counts!=Counter(requests.keys()):
        raise ValueError("Settled requests differ from cache")
    out={}
    names=[s for s,_ in panel()]
    for model in (A,G):
        calls=[x for x in records.values() if x["model"]==model and x["status"]=="settled"]
        expected=set()
        for s in names:
            for rep in range(1,6):
                for role in ROLES:
                    prefix=f"matched-debate-{s}-rep{rep}-enriched_intense-{role}-"
                    for arm in ("proposal","revision",*ARMS,"cap2"):
                        expected.add(prefix+arm)
                    if requests[model,prefix+"cap-0"]!=requests[model,prefix+"cap2-0"]:
                        raise ValueError("Different limit prompts")
        initial={x["tag"][:-2] for x in calls if x["tag"].endswith("-0")}
        if initial!=expected or len(initial)!=2450:
            raise ValueError("Missing or extra arm")
        out[model]=dict(planned=len(expected),settled=len(calls),format_retries=len(calls)-len(expected),
            input_tokens=sum(x["tin"] for x in calls),output_tokens=sum(x["tout"] for x in calls),
            estimated_usd=round(sum(x["cost"] for x in calls),7))
    return out


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
