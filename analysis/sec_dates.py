"""Join unique memo citations to SEC submission timestamps. Require SEC_USER_AGENT."""
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import json, os, re, sys, time
import requests


def records(data):
    for f,d,accepted in zip(data["form"],data["filingDate"],data["acceptanceDateTime"],strict=True):
        if accepted:
            dt = datetime.fromisoformat(accepted.replace("Z","+00:00"))
            if not dt.tzinfo:
                raise ValueError("Missing timezone")
            yield (f,d),dt.astimezone(ZoneInfo("America/New_York")).date().isoformat()


def audit(root,cache):
    cache.mkdir(exist_ok=True)
    def fetch(name):
        path=cache/name
        if not path.exists():
            time.sleep(.35)
            url=("https://www.sec.gov/files/" if name=="company_tickers.json" else "https://data.sec.gov/submissions/")+name
            r=requests.get(url,headers={"User-Agent":os.environ["SEC_USER_AGENT"]},timeout=40)
            r.raise_for_status()
            r.json()
            path.write_bytes(r.content)
        return json.loads(path.read_text())
    lookup={x["ticker"]:int(x["cik_str"]) for x in fetch("company_tickers.json").values()}
    # The historical issuer predates the 2026 XOM holding company.
    lookup["XOM"]=34088
    by=defaultdict(dict)
    for r in json.loads((root/"PACKAGE_MANIFEST.json").read_text())["runs"]:
        memo=(root/r["path"]/"shared_context/memo.txt").read_text()
        cutoff=re.search(r"As-of date: ([0-9-]+)",memo)[1]
        for block in re.split(r"(?m)^TICKER: ",memo)[1:]:
            dates=by[block.split()[0]]
            for key in re.findall(r"Filing Evidence \(([^,]+), filed ([0-9-]+)",block):
                dates[key]=min(cutoff,dates.get(key,cutoff))
    out={}
    for ticker,required in sorted(by.items()):
        data=fetch(f"CIK{lookup[ticker]:010d}.json")["filings"]
        found=defaultdict(list)
        for k,v in records(data["recent"]):
            found[k].append(v)
        for extra in data["files"]:
            if any(k not in found and extra["filingFrom"]<=k[1]<=extra["filingTo"] for k in required):
                for k,v in records(fetch(extra["name"])):
                    found[k].append(v)
        out[ticker]=[dict(form=k[0],filed=k[1],earliest_cutoff=d,accepted_dates=found[k])
                     for k,d in sorted(required.items())]
    return out


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
