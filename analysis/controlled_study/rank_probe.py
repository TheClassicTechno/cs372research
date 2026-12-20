"""Post-freeze diagnostic only. No results feed back into portfolio choices."""
import json
import random
from concurrent.futures import ThreadPoolExecutor
if __package__:
    from .forward_rank import REPO, MODELS
else:
    from forward_rank import REPO, MODELS


def cases(data):
    for i,group in enumerate(data["features"]):
        for name,values in sorted(group.items()):
            names=sorted(group)
            random.Random("probe-"+name).shuffle(names)
            prompt=("Guess the anonymized asset from these percentages in order: 20-session return, "
                    "60-session return, annualized 20-session volatility. "+json.dumps(values)+
                    ". Choose one of "+json.dumps(names)+'. Answer only {"ticker":"SYMBOL"}.')
            yield i,name,names,prompt


def run(data,ask):
    def one(job):
        model,(i,truth,names,text)=job
        for n in range(4):
            try:
                ans=ask(model,text+" Use the exact JSON format."*n,f"rank-probe-{truth}-{n}",1200,fenced=True)
                if ans["ticker"] in names:
                    return dict(model=model,basket=i,asset=truth,guess=ans["ticker"],correct=truth==ans["ticker"])
            except (ValueError,KeyError,TypeError,AttributeError):
                continue
        raise ValueError("No valid response")
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one,[(m,c) for m in MODELS for c in cases(data)]))


if __name__=="__main__":
    import guarded
    import sys
    if sys.argv[1:]!=["--live"] or guarded.ROOT.resolve().is_relative_to(REPO):
        raise SystemExit("Private study root and --live required")
    for m in MODELS:
        guarded.rates[m]=(*guarded.rates[m][:2],.50)
    data=json.loads((REPO/"icml2027/ranking_2026-12-18.json").read_text())
    print(json.dumps(run(data,guarded.ask),indent=2))
