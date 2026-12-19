"""Closed set issuer recognition on shuffled isolated disclosures."""

import json, random, re, sys
from pathlib import Path
from guarded import A, G, ask
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mask_assets import Mask

ROOT = Path(os.environ.get("DEBATE_ARCHIVE", "."))


def panel():
    rows = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text())["runs"]
    baselines = sorted(
        (r for r in rows if r["ablation"] == 7 and r["condition"] == "baseline"),
        key=lambda r: r["scenario"],
    )
    if len(baselines) != 35 or len(set(r["scenario"] for r in baselines)) != 35:
        raise ValueError("panel")
    for r in baselines:
        (p,) = (ROOT / r["path"]).rglob("memo.txt")
        yield r["scenario"], p.read_text()


def blocks(text):
    parts = re.split(r"(?m)^TICKER: ([A-Z]+)\s*$", text)
    out = dict(zip(parts[1::2], parts[2::2]))
    assets = set(
        re.search(r"(?m)^- Allocation universe: (.*)", text)[1].split(", ")
    ) - {"_CASH_"}
    if set(out) != assets and not (
        assets - set(out) == {"MSFT", "NVDA"}
        and "tickers not in snapshot data: MSFT, NVDA" in text
    ):
        raise ValueError("missing asset")
    return out


def blinded(s, text, seed, strong):
    assets = blocks(text)
    rng = random.Random(str(seed) + s)
    order = sorted(assets)
    rng.shuffle(order)
    mask = Mask(s, seed)
    target = order[0]
    snippet = mask.render(assets[target], strong)
    rng.shuffle(order)
    prompt = (
        'Identify the anonymized issuer from financial evidence. Choose one candidate even if unsure. Return only JSON {"ticker":"SYMBOL"}. Candidates: '
        + ", ".join(order)
        + "\n"
        + snippet
    )
    return target, order, prompt


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    cases = list(panel())
    for s, txt in cases:
        blocks(txt)

    def run(args):
        i, m, strong = args
        s, txt = cases[i]
        target, options, prompt = blinded(s, txt, 17, strong)
        tag = f"blind-{i}-{strong}"
        try:
            pick = ask(m, prompt, tag, 1400)["ticker"]
            return [s, m, strong, len(options), pick in options, pick == target]
        except Exception as e:
            print(tag, m, type(e).__name__, flush=True)
            return [s, m, strong, len(options), False, None]

    with ThreadPoolExecutor(4) as pool:
        data = list(
            pool.map(
                run,
                [(i, m, b) for i in range(35) for m in (A, G) for b in (True, False)],
            )
        )
    Path("recognition.json").write_text(json.dumps(data))
