"""Retrospective compact allocation sensitivity. No inline return information."""
from concurrent.futures import ThreadPoolExecutor
import json, re, random,sys,fcntl
from pathlib import Path
from numeric_mask import panel,blocks,features
from controlled import alloc,ROOT,yaml
from guarded import A,G,ask
import guarded


def cases():
    records=json.loads((ROOT/"icml2027/vintage_audit.json").read_text())
    for name,memo in panel():
        date=re.search(r"As-of date: ([0-9-]+)",memo)[1]
        source=records[date]
        q=yaml.safe_load((ROOT/"config/scenarios/baseline_sweep"/(name+".yaml")).read_text())["invest_quarter"]
        stocks={t:features(b) for t,b in blocks(memo).items()}
        base=("Historical simulation. Allocate a long-only portfolio for the following quarter. "
              "Use only the provided evidence as of "+date+". In order, rounded percentages show returns "
              "over 20,60,120,252 sessions, volatility over 20,60 and drawdowns over 60,252. "
              +json.dumps(stocks)+". Macro: unemployment %, headline and core CPI annual percentage changes, "
              "industrial production index. ")
        for arm in ["memo","vintage"]:
            macro=source["memo"] if arm=="memo" else {k:v["value"] for k,v in source["available"].items()}
            msg=base+json.dumps(macro,sort_keys=True)+(' Use only listed tickers. Give integer percentages totaling 100. '
                  'Return only a JSON object with key "weights" mapping chosen symbols to integers.')
            yield name,q,arm,list(stocks),msg


def one(job):
    (s,q,arm,stocks,msg),model=job
    for i in range(12):
        if i==7:
            msg+=" Limit to at most five symbols and explicitly verify that their sum is exactly 100 before returning JSON."
        try:
            w=alloc(ask(model,msg+" Check the sum and format."*i,f"vintage-{model}-{s}-{arm}-{i}",1500,fenced=True),stocks)
            return dict(scenario=s,quarter=q,arm=arm,model=model,weights=w,universe=stocks)
        except (TypeError,ValueError,AttributeError,KeyError):
            continue
    raise ValueError((s,arm,model))


if __name__=="__main__":
    root=guarded.ROOT.resolve()
    if sys.argv[1:]!=["--live"] or root.name!="history" or root.is_relative_to(ROOT):
        raise ValueError("Need private history folder and --live")
    for model,cap in [(A,.80),(G,.50)]:
        guarded.rates[model]=(*guarded.rates[model][:2],cap)
    with (root/"lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=[(case,m) for case in cases() for m in (A,G)]
        random.Random(20261220).shuffle(jobs)
        with ThreadPoolExecutor(8) as pool:
            results=list(pool.map(one,jobs))
        with (root/"panel.json").open("x") as f:
            json.dump(results,f,indent=1)
