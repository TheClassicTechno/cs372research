"""Offline verification of published counts. No model requests."""

from pathlib import Path
import json
from statistics import mean
from collections import Counter
from math import comb
import random


def load(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


def finance():
    rows = load("finance")
    x = {(r["basket"], r["rotation"], r["judge"]): r["pick"] for r in rows}
    assert len(x) == len(rows) == 80 and None not in x.values()
    return dict(
        picks={j: Counter(v for (i, r, k), v in x.items() if k == j) for j in "ag"},
        stable={
            j: sum(len({x[i, r, j] for r in range(4)}) == 1 for i in range(10))
            for j in "ag"
        },
        agree=sum(x[i, r, "a"] == x[i, r, "g"] for i in range(10) for r in range(4)),
    )


from itertools import combinations, product
from statistics import mean
import json
from pathlib import Path


def stats(rows):
    x = {(r["judge"], r["basket"], r["rep"], r["rotation"]): r["pick"] for r in rows}
    assert len(x) == len(rows) == 240
    for j in "ag":
        missing = 0
        baskets = []
        for i in range(10):
            match = [[], []]
            m = sum(x[j, i, r, t] is None for r, t in product(range(3), range(4)))
            missing += m
            for p, q in combinations(range(3), 2):
                for a, b in product(range(4), repeat=2):
                    y, z = x[j, i, p, a], x[j, i, q, b]
                    if y is not None and z is not None:
                        match[int(a != b)].append(y == z)
            baskets.append((m, mean(match[0]), mean(match[1])))
        for complete in [False, True]:
            values = [(a, b) for m, a, b in baskets if not complete or m == 0]
            print(
                j,
                missing,
                len(values),
                [round(mean(c) * 100, 2) for c in zip(*values)],
                sum(a > b for a, b in values),
                sum(a < b for a, b in values),
            )


first = load("finance_first")
assert sum(r["pick"] is None for r in first) == 2
assert finance()["agree"] == 12 and finance()["stable"] == dict(a=1, g=1)
rows = load("rotate")
assert sum(r["pick"] is None for r in rows) == 7
for j, a, b in [("a", 92.8, 52.4), ("g", 100, 41.7)]:
    rates = []
    for i in range(10):
        cells = [r for r in rows if r["judge"] == j and r["basket"] == i]
        assert len(cells) == 12
        for rep in range(3):
            for col in zip(*(r["order"] for r in cells if r["rep"] == rep)):
                assert sorted(col) == [0, 1, 2, 3]
        pairs = [
            (x, y)
            for x, y in combinations(cells, 2)
            if x["rep"] != y["rep"] and x["pick"] and y["pick"]
        ]
        rates.append(
            [
                mean(
                    x["pick"] == y["pick"]
                    for x, y in pairs
                    if (x["rotation"] == y["rotation"]) == same
                )
                for same in [True, False]
            ]
        )
    assert [round(100 * mean(k), 1) for k in zip(*rates)] == [a, b]
    assert sum(x > y for x, y in rates) == 9
print(finance())
stats(rows)
