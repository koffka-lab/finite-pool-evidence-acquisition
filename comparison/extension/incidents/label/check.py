"""Independent standard-library checks of the complete labeling records and tables."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT/"records"
ANALYSIS = ROOT/"analysis"
KEY = ("seed","task","view","bank","cap","method")
COST = (40,1,2,4)
N = 146
FIRST = 881220001


def rows(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def near(x,y):
    check(math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-8), f"{x} differs from {y}")


def unpack(value):
    check(len(value)==38 and int(value[-2:],16)%64==0, "Invalid row bits")
    return {i for i,b in enumerate(f"{int(value,16):0152b}"[:N]) if b=="1"}


def verify():
    design = json.loads((RECORDS/"design.json").read_text())
    checks = json.loads((ANALYSIS/"checks.json").read_text())
    hashes = {**design["recorded"]["sources"], **design["source"], **checks["source"]}
    for rel,h in hashes.items():
        check(hashlib.sha256((ROOT.parents[2]/rel).read_bytes()).hexdigest()==h,rel)
    locks, errors, totals, cells = {}, defaultdict(list), defaultdict(list), defaultdict(list)
    for j in range(0,64,16):
        path = RECORDS/f"requests_{j:02}.csv.gz"
        check(hashlib.sha256(path.read_bytes()).hexdigest()==checks["inputs"][path.name],"Ledger hash")
        for i,r in enumerate(rows(path)):
            key = tuple(r[k] for k in KEY)
            check(key not in locks and int(r["seed"])==FIRST+j+i//324, "Duplicate or reordered draw")
            check(r["method"] in design["methods"],"Policy")
            bought = [set() for _ in COST]
            for ids, cols in json.loads(r["calls"]):
                check(len(set(ids))==len(ids) and set(ids)<=set(range(N)), "Invalid row")
                for col in cols:
                    check(0<=col<len(COST) and bought[col].isdisjoint(ids), "Duplicate call")
                    bought[col].update(ids)
            counts = tuple(map(len,bought))
            check(counts == tuple(int(r[c]) for c in ("gold","proxy1","proxy2","proxy3")), "Counts")
            spent = sum(n*p for n,p in zip(counts,COST))
            near(spent,r["spent"])
            near(spent+4600,r["total_with_bank"])
            near(int(r["budget"]),int(N*40*float(r["cap"])))
            check(spent<=int(r["budget"]), "Initial cap")
            pred = unpack(r["pred_bits"])
            near(len(pred),r["predicted_errors"])
            if r["accepted_bits"]:
                accepted = unpack(r["accepted_bits"])
                check(accepted.isdisjoint(bought[0]),"Accepted paid row")
                near(len(accepted),r["accepted"])
                near(N-counts[0]-len(accepted),r["abstained"])
            errors[r["cap"],r["method"],r["seed"]].append(100*int(r["errors"])/N)
            locks[key] = (len(pred),int(r["true_errors"]),spent)
        seen = set()
        for r in rows(ANALYSIS/f"audit_{j:02}.csv.gz"):
            key = tuple(r[k] for k in KEY)
            pred,truth,spent = locks[key]
            eps = float(r["epsilon"])
            looks = int(r["looks"])
            item = key,eps,looks
            check(item not in seen and eps in (.05,.1,.2) and looks in (1,5), "Audit key")
            check(j<=int(r["seed"])-FIRST<j+16, "Audit block")
            seen.add(item)
            n,x,lo,hi,cost,ret,miss = (int(r[c]) for c in
                ("sample","observed","lo","hi","tariff","success","miss"))
            possible = (4380-spent)//40
            grid = {math.ceil(k*possible/looks) for k in range(looks+1)}
            check(n in grid and (ret or n==possible) and 0<=x<=n, "Prefix")
            near(cost,spent+40*n)
            check(0<=lo<=hi<=N and cost<=4380, "Bounds")
            near(ret,max(pred-lo,hi-pred)<=N*eps)
            near(miss,ret and abs(pred-truth)>N*eps)
            totals[looks].append((ret,miss,cost))
            cells[looks,eps,r["cap"],r["method"]].append((ret,miss,cost))
        near(len(seen),31104)
    near(len(locks),20736)
    near(len(errors),64*27)
    check(all(len(v)==12 for v in errors.values()), "Unpaired panels")
    blocks = defaultdict(list)
    for (c,m,_), values in errors.items():
        blocks[c,m].append(fmean(values))
    for r in rows(ANALYSIS/"summary.csv"):
        near(fmean(blocks[r["cap"],r["method"]]),r["error_pct"])
        near(r["n"],768)
    contrasts = list(rows(ANALYSIS/"contrasts.csv"))
    near(len(contrasts),108)
    for r in contrasts:
        a = blocks[r["cap"],r["method"]]
        b = blocks[r["cap"],r["reference"]]
        diff = [u-v for u,v in zip(a,b,strict=True)]
        near(fmean(diff),r["difference"])
        near(stdev(diff)/8,r["mcse"])
        if r["lower"]:
            half = float(r["bootstrap_se"])*float(r["critical"])
            near(fmean(diff)-half,r["lower"])
            near(fmean(diff)+half,r["upper"])
    for r in rows(ANALYSIS/"certificates.csv"):
        ret,miss,cost = zip(*cells[int(r["looks"]),float(r["epsilon"]),r["cap"],r["method"]])
        near(r["n"],len(ret))
        near(r["returns"],sum(ret))
        near(r["misses"],sum(miss))
        near(r["mean_tariff"],fmean(cost))
    for r in rows(ANALYSIS/"totals.csv"):
        ret,miss,cost = zip(*totals[int(r["looks"])])
        near(len(ret),62208)
        near(r["returns"],sum(ret))
        near(r["misses"],sum(miss))
        near(r["cost"],fmean(cost))
    print("Checked 20,736 completed classifications, 108 contrasts and 124,416 follow-up decisions.")


if __name__=="__main__":
    verify()
