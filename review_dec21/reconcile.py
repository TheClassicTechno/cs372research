"""Compare printed memo fields with the same month across later archived vintages."""
import csv, hashlib, json, sys
from pathlib import Path
from collections import Counter
from decimal import Decimal
ROOT=Path(__file__).resolve().parents[1]
SERIES={"CPI":"CPIAUCSL","CORE":"CPILFESL","UNEMP":"UNRATE","INDPRO":"INDPRO"}

def classify(target, points):
    if target==points[0]: return "as_of"
    if target in points[1:]: return "later_exact"
    if abs(target-points[0])<=Decimal("0.05"): return "near_as_of"
    return "unresolved"

def run(cache):
    archive=json.loads((ROOT/"icml2027/vintage_audit.json").read_text())
    histories={}
    for cutoff,r in sorted(archive.items()):
        for key,series in SERIES.items():
            raw=(cache/f"{series}_{cutoff}.csv").read_bytes()
            if hashlib.sha256(raw).hexdigest()!=r["available"][key]["sha256"]:
                raise ValueError("vintage hash changed")
            reader=csv.reader(raw.decode().splitlines())
            if next(reader)!=["observation_date",series+"_"+cutoff.replace("-","")]:
                raise ValueError("unexpected vintage")
            histories[key,cutoff]={d:Decimal(v) for d,v in reader if v not in ("",".")}
    rows=[]
    for c,r in sorted(archive.items()):
        for k in SERIES:
            d=r["available"][k]["month"]
            vals=[]
            for v in sorted(archive):
                if v<c: continue
                h=histories[k,v]
                if d not in h:continue
                x=h[d]
                if k in ("CORE","CPI"):x=100*(x/h[str(int(d[:4])-1)+d[4:]]-1)
                vals.append(round(x,2))
            if vals[0]!=Decimal(str(r["available"][k]["value"])):raise ValueError("as-of mismatch")
            rows.append([c,k,d,len(vals)-1,classify(Decimal(str(r["memo"][k])),vals)])
    return dict(summary=Counter(r[-1] for r in rows),rows=rows)
if __name__=="__main__":print(json.dumps(run(Path(sys.argv[1])),indent=2))
