"""New compact role-profile comparison. Distinct from the original protocol."""

import json, sys, math, random, yaml
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from guarded import A, G, ask
from identify import panel, blocks
from prepare_controls import conditions, ARMS, respects_limit, ROOT

ROLES = ("macro", "technical")


def system(role, tier, stage):
    prof = yaml.safe_load(
        (ROOT / f"config/agent_profiles/{role}_{tier}.yaml").read_text()
    )
    return "\n".join(
        (ROOT / "multi_agent/prompts" / file).read_text()
        for file in prof["system_prompts"][stage]
        if file.endswith(".txt")
    )


def js(a, b):
    out = 0.0
    for k in a.keys() | b.keys():
        x, y = a.get(k, 0), b.get(k, 0)
        for p in (x, y):
            if p:
                out += 0.5 * p * math.log2(2 * p / (x + y))
    return out


def alloc(d, assets):
    w = d["weights"]
    if (
        not w
        or not w.keys() <= set(assets)
        or any(type(v) != int or v < 0 for v in w.values())
        or sum(w.values()) != 100
    ):
        raise ValueError("allocation")
    return {k: v / 100 for k, v in w.items()}


def meanpair(pair):
    a, b = pair
    return {k: (a.get(k, 0) + b.get(k, 0)) / 2 for k in a.keys() | b.keys()}


def run(case, *, replicate=None, out_dir=None, matched=False):
    # Keep the original execution path for legacy replay. For new draws, the
    # replicate ID separates cached requests without changing prompt text.
    if replicate is not None and (type(replicate) is not int or replicate < 1 or out_dir is None):
        raise ValueError("Positive replicate ID and separate output directory required")
    if matched and replicate is None:
        raise ValueError("Matched study requires a replicate")
    i, s, text, m = case
    stocks = blocks(text)
    assets = sorted(stocks) + ["_CASH_"]
    data = (
        text.split("TICKER:")[0][:4300]
        + "\n"
        + "\n".join(k + ": " + v[:1500] for k, v in stocks.items())
    )
    fmt = (
        '\nFor this controlled study override other output formats. Answer only JSON {"weights":{"ticker":integer_percent},"reason":"brief evidence, risk and rationale under 50 words"}. Choose 2 to 5 assets from '
        + str(assets)
        + ". Sum EXACTLY 100 integer points. No other keys. Omit zero weights."
    )
    tag = "debate-" + s
    out = {"scenario": s, "model": m}
    path = Path("debaterecord-" + m + "-" + s + ".json")
    if replicate is not None:
        tag += "-rep" + str(replicate)
        out["replicate"] = replicate
        path = Path(out_dir) / ("rep" + str(replicate)) / path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)

    def response(role, tier, stage, suffix, context):
        base = system(role, tier, stage) + "\n" + data + "\n" + context + fmt
        for retry in range(8 if matched else 4):
            try:
                ans = ask(
                    m,
                    base,
                    tag + "-" + tier + "-" + role + "-" + suffix + "-" + str(retry),
                    1400,
                )
                w = alloc(ans, assets)
                return w, ans
            except (ValueError, TypeError, KeyError, AttributeError):
                if retry == 2:
                    base += " Use exactly _CASH_ for cash. Return valid JSON, with 100 total points in at most five valid symbols."
                base += "\nThe previous format failed validation. Check asset names and sum to 100."
        raise ValueError("allocation")

    order = ["standard", "enriched_intense"]
    random.Random(s).shuffle(order)
    if matched:
        order = ["enriched_intense"]
        tag = "matched-" + tag
    for tier in order:
        result = out[tier] = {}
        try:
            prop = [
                response(
                    r,
                    tier,
                    "propose",
                    "proposal",
                    "Propose a portfolio for the coming quarter.",
                )
                for r in ROLES
            ]
            result["proposal"] = [x[0] for x in prop]
            revise = [
                response(
                    r,
                    tier,
                    "revise",
                    "revision",
                    "Critique your peer briefly and revise your allocation. Your proposal and peer proposal in order: "
                    + json.dumps([prop[j][1], prop[1 - j][1]]),
                )
                for j, r in enumerate(ROLES)
            ]
            result["revision"] = [x[0] for x in revise]
            if tier == "standard":
                continue
            p, q = js(*result["proposal"]), js(*result["revision"])
            result.update(initial_js=p, revised_js=q)
            arms = list(ARMS)
            if matched:
                arms.append("cap2")
            random.Random(s + str(replicate) if matched else s).shuffle(arms)
            for arm in arms:
                flags = conditions("cap" if arm == "cap2" else arm, p, q)
                ins = "Recheck your revision once."
                if flags["nudge"]:
                    ins += " Reconsider whether agreement with your peer displaced independent evidence."
                if flags["apply_limit"]:
                    ins += " Compared with your ORIGINAL proposal change at most TWO asset weights, each by at most FIVE percentage points including cash."
                try:
                    pair = [
                        response(
                            r,
                            tier,
                            "revise",
                            arm,
                            ins
                            + " Original proposal, own revision and peer revision: "
                            + json.dumps([prop[j][1], revise[j][1], revise[1 - j][1]]),
                        )[0]
                        for j, r in enumerate(ROLES)
                    ]
                    result[arm] = pair
                    result[arm + "_adherence"] = [
                        respects_limit(x, y) for x, y in zip(result["proposal"], pair)
                    ]
                except Exception as ex:
                    result[arm + "_error"] = type(ex).__name__
        except Exception as ex:
            result["error"] = type(ex).__name__
    with path.open("x" if replicate is not None else "w") as stream:
        json.dump(out, stream)


if __name__ == "__main__":
    cases = list(panel())
    with ThreadPoolExecutor(int(sys.argv[2])) as pool:
        list(
            pool.map(
                run,
                [
                    (i, s, t, m)
                    for i, (s, t) in enumerate(cases[: int(sys.argv[1])])
                    for m in [G, A]
                ],
            )
        )
