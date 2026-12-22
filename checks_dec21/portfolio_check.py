"""Unweighted basket averages of cross-round matching decisions."""

import json
from pathlib import Path
from statistics import mean
from collections import Counter
from itertools import product


def compare(rows):
    lookup = {
        (x["judge"], x["basket"], x["rep"], x["pos"], x["letter"]): x for x in rows
    }
    if len(lookup) != len(rows) or len(rows) != 640:
        raise ValueError("Expected 640 unique observations")
    results = {}
    for judge in "ag":
        baskets = []
        for i in range(10):
            cells = list(product(range(4), repeat=2))
            per_round = []
            for rep in [0, 1]:
                sub = [lookup[(judge, i, rep) + cell] for cell in cells]
                for choice in range(4):
                    if (
                        len(
                            {
                                (r["order"].index(choice), r["labels"][choice])
                                for r in sub
                            }
                        )
                        != 16
                    ):
                        raise ValueError("Unbalanced slot and letter")
                per_round.append([r["pick"] for r in sub])
            denom = Counter()
            hits = Counter()
            valid = Counter()
            for u, (p, l) in enumerate(cells):
                for v, (q, m) in enumerate(cells):
                    if l != m and p != q:
                        continue
                    group = "position" if p != q else "letter" if l != m else "repeat"
                    denom[group] += 1
                    a, b = per_round[0][u], per_round[1][v]
                    if a is not None and b is not None:
                        valid[group] += 1
                        hits[group] += int(a == b)
            modal = []
            for vals in per_round:
                freq = Counter(x for x in vals if x is not None)
                modal.append({k for k, v in freq.items() if v == max(freq.values())})
            baskets.append((hits, valid, denom, modal))

        def rate(g, kind):
            vals = []
            for h, v, n, _ in baskets:
                if kind == "observed":
                    vals.append(h[g] / v[g])
                elif kind == "low":
                    vals.append(h[g] / n[g])
                else:
                    vals.append((h[g] + n[g] - v[g]) / n[g])
            return round(100 * mean(vals), 2)

        results[judge] = dict(
            missing=sum(r["pick"] is None for r in rows if r["judge"] == judge),
            modal_same=sum(m[0] == m[1] for _, _, _, m in baskets),
            modal_tie=sum(len(t) > 1 for *_, m in baskets for t in m),
            **{
                g: [rate(g, k) for k in ["observed", "low", "high"]]
                for g in ["repeat", "position", "letter"]
            },
        )
    return results


if __name__ == "__main__":
    print(
        json.dumps(
            compare(json.loads(Path(__file__).with_name("balanced.json").read_text())),
            indent=2,
        )
    )
