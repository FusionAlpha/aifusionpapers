"""Pair the strongest returned root of each propagation sign at the same wave number."""
import csv
from pathlib import Path
from statistics import median

from paper_paths import DATA

data=DATA
def rows(name):
    with (data/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

def upper(rows):
    result={}
    for row in rows:
        k=float(row["ky"])
        if k not in result or float(row["gamma"])>float(result[k]["gamma"]):
            result[k]=row
    return result

out=[]
for branch,sign in [("ITG",-1),("TEM",1)]:
    if branch=="ITG":
        red=upper(r for r in rows("paper_fast_v2") if r["case"]==branch and r["rep"]=="1")
        ref=upper(r for r in rows("paper_ref_v2") if r["case"]==branch)
    else:
        red=upper(rows("tem_candidates_MGK0D"))
        ref=upper(rows("tem_candidates_MGK1D"))
    qlk=upper(r for r in rows("qualikiz_cbc") if sign*float(r["omega"])>0 and float(r["gamma"])>0)
    assert set(red)==set(ref) and set(ref)<=set(qlk)
    for k in sorted(ref):
        row={"branch":branch,"ky":k}
        for model,raw in [("MGK1D",ref[k]),("MGK0D",red[k]),("QuaLiKiz",qlk[k])]:
            for key in ["omega","gamma"]:
                row[model+"_"+key]=float(raw[key])
        out.append(row)
with (data/"qualikiz_comparison.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for branch in ("ITG","TEM","pooled"):
    rr=[r for r in out if branch=="pooled" or r["branch"]==branch]
    for m in ("MGK0D","QuaLiKiz"):
        errors=[median(100*abs(r[m+"_"+q]/r["MGK1D_"+q]-1) for r in rr) for q in ("omega","gamma")]
        print(branch,m,len(rr),*(round(v,1) for v in errors))
