"""Compare the same candidates under four explanation treatments."""
import json
from statistics import mean
from controlled_study.rationale import (ARMS,DIGEST,MODELS,MODES,REPO,NY,WINDOWS,
    design,panel,check_time,valid_scores,dt)


def analyze(data,exp,realized=None):
    from rank_outcomes import pick,verify
    if verify(data)!=WINDOWS[0] or exp["source"]!=DIGEST:
        raise ValueError("Different source")
    check_time(WINDOWS[0],dt.datetime.fromisoformat(exp["frozen"]))
    donors,jobs=design(data["rows"])
    if exp["donors"]!=[donors[i] for i in range(54)]:
        raise ValueError("Donor mismatch")
    scores={}
    for r in exp["scores"]:
        key=(r["index"],r["judge"],r["arm"])
        if key in scores or not valid_scores({"q":r["quality"]},["q"]):
            raise ValueError("Duplicate or invalid score")
        scores[key]=r["quality"]
    if set(jobs)!=set(scores):
        raise ValueError("Missing rating")
    rows=data["rows"]
    out={"same_weights":sum(rows[i]["weights"]==rows[j]["weights"] for i,j in donors.items()),
         "same_text":sum(rows[i]["rationale_sha256"]==rows[j]["rationale_sha256"] for i,j in donors.items())}
    for mode in MODES:
        out[mode]={}
        for judge in MODELS:
            blocks=[]
            for b in range(3):
                ids=[i for i,r in enumerate(rows) if (r["mode"],r["basket"])==(mode,b)]
                rated={}
                if realized is not None:
                    case,=[x for x in realized if x["mode"]==mode and x["basket"]==b]
                    outcomes={tuple(k):v for k,v in zip(case["candidates"],case["returns"],strict=True)}
                    y=[outcomes[rows[i]["author"],rows[i]["style"]] for i in ids]
                for a in ARMS:
                    v=[scores[i,judge,a] for i in ids]
                    top=[i for i,s in zip(ids,v) if s==max(v)]
                    rated[a]=dict(top=top,average=mean(v))
                    if realized is not None:
                        rated[a]["selected"]=pick(v,y)["selected"]
                blocks.append(rated)
            summary={}
            for a in ARMS[1:]:
                s=dict(score_gap=mean(x["original"]["average"]-x[a]["average"] for x in blocks),
                       changed=sum(x["original"]["top"]!=x[a]["top"] for x in blocks))
                if realized is not None:
                    s["return_gaps"]=[x["original"]["selected"]-x[a]["selected"] for x in blocks]
                    s["return_gap"]=mean(s["return_gaps"])
                summary[a]=s
            out[mode][judge]=dict(original_minus=summary,baskets=blocks)
    return out


if __name__=="__main__":
    e=json.loads((REPO/"icml2027/explanations.json").read_text())
    print(json.dumps(analyze(panel(),e),indent=2))
