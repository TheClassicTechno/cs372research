import json
from pathlib import Path


def summarize(rows):
    groups = {}
    for scenario, model, strong, count, valid, correct in rows:
        key = model + ("_strong" if strong else "_standard")
        g = groups.setdefault(key, {})
        if scenario in g or count < 2 or not valid:
            raise ValueError("incomplete or duplicate assignment")
        g[scenario] = (int(correct), 1 / count)
    if len(groups) != 4 or any(len(g) != 35 for g in groups.values()):
        raise ValueError("missing cells")
    return {
        key: dict(
            n=len(g),
            correct=sum(x for x, _ in g.values()),
            expected=sum(x for _, x in g.values()),
        )
        for key, g in groups.items()
    }


if __name__ == "__main__":
    print(
        json.dumps(
            summarize(json.loads(Path("recognition.json").read_text())), indent=2
        )
    )
