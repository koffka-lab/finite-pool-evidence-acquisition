"""Reconstruct principal estimates and check accounting without scientific packages."""
import csv
import gzip
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def check(predicate, key):
    if not predicate:
        raise ValueError(key)


def close(x, y):
    check(math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=1e-9), (x, y))


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name, "rt", newline="") as f:
        return list(csv.DictReader(f))


def group(records, dims, count):
    out = defaultdict(dict)
    for r in records:
        key = tuple(r[k] for k in dims)
        check(r["seed"] not in out[key], key)
        out[key][r["seed"]] = r
    check(len(records) == count, (len(records), count))
    return out


def cells(by, summary, dims, result, price, multiplier, n, cost_key, error_key, miss=None):
    check(len(by) == len(summary), dims)
    for c in summary:
        key = tuple(c[k] for k in dims)
        block = list(by.pop(key).values())
        check(len(block) == int(c[n]), key)
        returns = [r for r in block if r[result] == "1"]
        close(len(returns), c["returns"])
        close(fmean(float(r[price]) for r in block)*multiplier, c[cost_key])
        if miss:
            close(sum(int(r["miss"]) for r in block), c[miss])
        if returns:
            close(fmean(float(r["abs_error" if result == "returned" and "abs_error" in r else "error"])
                        for r in returns), c[error_key])
        else:
            check(not c[error_key], key)
    check(not by, dims)


def history():
    dims = ["panel", "task", "epsilon", "epoch", "design"]
    records = rows("history/results/requests.csv.gz")
    for r in records:
        returned = r["action"] != "abstain"
        r["ok"] = str(int(returned))
        lim = 50 if r["epoch"] == "1" else 25
        check(0 <= float(r["paid_pct"]) <= lim+1e-8, r)
        check(bool(r["draw_sha256"]) == bool(r["error"]) == returned, r)
        check(float(r["planned_bound"]) < float(r["epsilon"]), r)
        close(r["miss"], int(returned and float(r["error"]) > float(r["epsilon"])))
    cells(group(records, dims, 4608), rows("history/results/summary.csv"), dims,
          "ok", "paid_pct", 1, "n", "paid_pct", "error", "misses")


def images():
    dims = ["solver", "mode", "price", "cap", "arm"]
    records = rows("real/native/requests.csv") + rows("real/centered/requests.csv")
    for r in records:
        close(r["tariff"], float(r["audit"])+float(r["production"]))
        check(0 <= float(r["tariff"]) <= float(r["cap"])*51200, r)
        if int(r["returned"]):
            check(float(r["radius"]) <= 0.1+1e-10, r)
            close(r["miss"], int(float(r["error"]) > .1))
    cells(group(records, dims, 3456), rows("real/results/cells.csv"), dims,
          "returned", "tariff", 1/512, "draws", "tariff_pct", "mean_error", "missed")


def full():
    dims = ["task", "radius", "cap", "policy"]
    records = rows("matrix/results/requests.csv.gz")
    for r in records:
        close(r["tariff_pct"], float(r["audit_tariff_pct"])+float(r["production_tariff_pct"]))
        check(0 <= float(r["tariff_pct"]) <= 100*float(r["cap"])+1e-8, r)
        if int(r["success"]):
            check(float(r["bound"]) <= float(r["radius"])+1e-10, r)
            close(r["miss"], int(float(r["error"]) > float(r["bound"])+1e-10))
    summary = rows("matrix/results/cells.csv")
    for c in summary:
        c["n"] = 64
    cells(group(records, dims, 3840), summary, dims,
          "success", "tariff_pct", 1, "n", "mean_cost_pct", "mean_error", "misses")


def scalar():
    dims = ["cap", "method"]
    records = rows("scalar/results/worlds.csv")
    for r in records:
        cap = 100*float(r["cap"])
        close(r["spent_pct"], 100*float(r["tariff"])/float(r["census"]))
        check(0 <= float(r["spent_pct"]) <= cap+1e-8, r)
        if r["method"] != "pooled":
            check(float(r["max_client_pct"]) <= cap+1e-8, r)
        if int(r["returned"]):
            close(abs(float(r["estimate"])-float(r["truth"])), r["abs_error"])
    by = group(records, dims, 1280)
    cells(by.copy(), rows("scalar/results/outcomes.csv"), dims, "returned",
          "spent_pct", 1, "n", "spent_pct", "mae")
    proj = group(rows("matrix/results/projection.csv"), ["cap"], 128)
    pairs = rows("coordinate.csv")
    check(len({(p["cap"],p["control"]) for p in pairs}) == len(pairs) == 16, "contrasts")
    for p in pairs:
        m = proj[p["cap"],]
        q = by[p["cap"], p["control"]]
        check(m.keys() == q.keys() and len(q) == 64, "pairing")
        for seed in m:
            close(m[seed]["target"], q[seed]["truth"])
        close(p["centered_within_local"], sum(int(r["within_local"]) for r in m.values()))
        close(p["centered_mae"], fmean(float(x["abs_error"]) for x in m.values()))
        close(p["control_mae"], fmean(float(x["abs_error"]) for x in q.values()))
        close(p["control_minus_centered"], float(p["control_mae"])-float(p["centered_mae"]))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["history", "real", "matrix", "scalar", "est", "label"]:
        if name in ("est", "label"):
            subprocess.run([sys.executable, "-B", ROOT/"incidents"/name/"check.py"], check=True)
        else:
            {"history":history,"real":images,"matrix":full,"scalar":scalar}[name]()
        print("Verified", name, flush=True)
