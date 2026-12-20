"""Freeze a price-only paper simulation before entry. No order placement."""
import datetime
import json
import random
import sys
from pathlib import Path
from guarded import A, G, ask


def propose(model, text, tag, aliases):
    for i in range(6):
        if i==4:
            text += " Output just the JSON object without any prose or markdown."
        try:
            w = ask(model, text, tag+str(i), 1400, fenced=True)["weights"]
            if (isinstance(w, dict) and set(w)==set(aliases) and
                    all(type(v) is int and v>=0 for v in w.values()) and sum(w.values())==100):
                return w
        except (AttributeError, TypeError, ValueError, KeyError):
            continue
    raise ValueError("No valid response")


def freeze(features):
    allocations = []
    for i, group in enumerate(features):
        names = sorted(group)
        random.Random(20261219+i).shuffle(names)
        aliases = dict(zip("ABCD", names))
        base = ('Simulated 10-session long-only portfolio. Each asset shows 20 and 60 session returns and '
                'annualized 20-session volatility, in percent. Give integer percentage weights totaling 100. '
                'Return only JSON with key "weights" mapping every letter to a number. ' +
                json.dumps({a: group[t] for a,t in aliases.items()}))
        row = {}
        for m in [A,G]:
            prompts = [base+" Emphasize "+s for s in ["momentum.", "risk reduction."]]
            first = [propose(m,p,f"forward-{i}-{j}-initial",aliases) for j,p in enumerate(prompts)]
            last = [propose(m,p+f" Your proposal {first[j]}. Peer proposal {first[1-j]}. Revise or keep.",
                            f"forward-{i}-{j}-final",aliases) for j,p in enumerate(prompts)]
            row[m] = {t:(last[0][a]+last[1][a])/200 for a,t in aliases.items()}
        allocations.append(row)
    return allocations


if __name__=="__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    now = lambda: datetime.datetime.now(datetime.timezone.utc)
    deadline = datetime.datetime(2026,12,21,14,30,tzinfo=datetime.timezone.utc)
    if now()>=deadline or data["cutoff"]!="2026-12-18":
        raise ValueError("Outside freeze window")
    data.update(allocations=freeze(data["features"]), frozen=now().isoformat(),
                rule="Buy and hold Dec 21 close to Jan 6 close. Unadjusted price returns vs equal weights per group. No dividends or fees. Withhold for missing observations.")
    if now()>=deadline:
        raise ValueError("Too late")
    print(json.dumps(data, indent=2))
