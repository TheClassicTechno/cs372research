"""Recognition using only a fixed whitelist of rounded, dimensionless features."""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from identify import panel, blocks, blinded
from guarded import ask, A, G

FIELDS = ("RET20", "RET60", "RET120", "RET252", "VOL20", "VOL60", "DD60", "MDD1Y")


def features(block):
    values = []
    for field in FIELDS:
        matches = re.findall(r"(?m)^\s*\[[A-Z]+-" + field + r"\][^\n:]*:\s*([+-]?\d+(?:\.\d+)?)%\s*$", block)
        if len(matches) != 1:
            raise ValueError(field)
        values.append(round(float(matches[0])))
    return values


def cases():
    for s, text in panel():
        target, order, _ = blinded(s, text, 17, True)
        vec = features(blocks(text)[target])
        prompt = ('Identify the anonymized issuer from financial evidence. Choose one candidate even if unsure. '
                  'Return only JSON {"ticker":"SYMBOL"}. Candidates: ' + ', '.join(order) +
                  '\nRounded percentages in this order: returns over 20, 60, 120 and 252 sessions, '
                  'annualized volatility over 20 and 60 sessions, drawdown over 60 sessions and maximum drawdown over a year. '
                  + json.dumps(vec))
        yield s, target, order, prompt


def one(job):
    (s, target, order, prompt), m = job
    for i in range(4):
        try:
            result = ask(m, prompt, "numeric-" + s + (f"-try{i}" if i else ""), 1400)["ticker"]
            if result in order:
                break
        except (AttributeError, TypeError, ValueError, KeyError):
            continue
    else:
        raise ValueError("No valid guess")
    if result not in order:
        raise ValueError("Invalid response")
    return [s, m, len(order), result == target]


if __name__ == "__main__":
    rows = list(cases())
    if "--live" in sys.argv:
        with ThreadPoolExecutor(4) as pool:
            print(json.dumps(list(pool.map(one, [(r, m) for r in rows for m in (A, G)]))))
    else:
        print(len(rows))
