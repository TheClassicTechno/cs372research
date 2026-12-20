"""Check a frozen ranking panel without fetching prices or calling a provider."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from rank_outcomes import verify, MODELS, MODES


def summarize(data):
    verify(data)
    out={}
    for m in MODES:
        counts={"distinct_weights":[],"same_top_set":0}
        for i in range(3):
            rows=[r for r in data["rows"] if r["mode"]==m and r["basket"]==i]
            counts["distinct_weights"].append(len({tuple(sorted(r["weights"].items())) for r in rows}))
            tops=[]
            for model in MODELS:
                pts=np.array([sum(r["ratings"][model]["full"].values()) for r in rows])
                tops.append(set(np.flatnonzero(pts==pts.max())))
            counts["same_top_set"]+=int(tops[0]==tops[1])
        out[m]=counts
    return out


if __name__=="__main__":
    raw=Path(sys.argv[1]).read_bytes()
    print(json.dumps({"sha256":hashlib.sha256(raw).hexdigest(),
                      "decisions":summarize(json.loads(raw))},indent=2))
