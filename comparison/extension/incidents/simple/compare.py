"""Post hoc public-score controls on the paid OpenRCA2 uniform samples."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EST = HERE.parent / "est"
sys.path.insert(0, str(EST))
from analyse import PANEL, ORDER, records
from acquire import C, N, CAPS, START, DRAWS, REC, acquire_oracle, digest, draw, pools
from audit import CAP, EPS, audit
from stats import intervals, save

NEW = ["difference", "regression"]
METHODS = NEW + ORDER
KEY = ["seed", "cap", *PANEL]


def estimate(z, ids, paid):
    """Only public scores, purchased indices and their binary responses enter."""
    z, ids, y = np.asarray(z, float), np.asarray(ids), np.asarray(paid, float)
    if (z.ndim != 1 or ids.ndim != 1 or y.shape != ids.shape or not len(ids)
            or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= len(z)).any()
            or len(np.unique(ids)) != len(ids) or not np.isin(y, [0, 1]).all()
            or not ((0 <= z) & (z <= 1)).all()):
        raise ValueError("Invalid sample or score")
    zs = z[ids]
    v = zs - zs.mean()
    slope = 0. if np.ptp(zs) == 0 else float((v @ (y - y.mean())) / (v @ v))
    shift = float(z.mean() - zs.mean())
    return [(name, float(y.mean() + b * shift), b, shift)
            for name, b in zip(NEW, [1., slope], strict=True)]


def controls(source, data, offset):
    """Regenerate the sample from the seed, then check it against each uniform ledger."""
    requests, checks = [], []
    for ref, row in enumerate(records(source)):
        if row["method"] != "uniform":
            continue
        key = row["task"], row["view"], int(row["bank"])
        X, D = data[key]
        seed, cap = int(row["seed"]), float(row["cap"])
        pilot, rs = draw(seed)
        budget = int(N * C[0] * cap)
        left = np.setdiff1d(np.arange(N), pilot)
        n = int(budget // C[0])
        ids = np.r_[pilot, np.random.default_rng(rs).permutation(left)[:n-len(pilot)]]
        buy, seen, calls = acquire_oracle(D, budget)
        paid = buy(ids, [0])[:, 0]
        spent = int(seen.sum(0) @ C)
        if (calls != json.loads(row["calls"]) or spent != int(row["spent"])
                or budget != int(row["budget"]) or rs != int(row["draw_seed"])
                or row["paid_hash"] != digest(D[seen].tobytes())
                or float(row["estimate"]) != paid.mean()):
            raise ValueError("Unmatched uniform receipt")
        locked = estimate(1-X[:, 6], ids, paid)
        truth = float(D[:, 0].mean())
        for name, point, slope, shift in locked:
            rid = offset + len(requests)
            requests.append(dict(id=rid, uniform_id=ref, seed=seed, cap=cap, task=key[0],
                view=key[1], bank=key[2], method=name, budget=budget, spent=spent,
                with_bank=spent+4600, gold=n, proxy=0, slope=slope, shift=shift,
                sample_mean=paid.mean(), estimate=point, truth=truth, loss=100*abs(point-truth),
                signed=100*(point-truth), outside=int(not 0 <= point <= 1)))
            for looks in (1, 5):
                for eps, a in audit(point, seen, spent, D, seed, looks).items():
                    checks.append(dict(id=rid, looks=looks, epsilon=eps, success=int(a["success"]),
                        misses=int(a["success"] and abs(point-truth) > eps+1e-12),
                        **{k: a[k] for k in ("tariff","sample","observed","lo","hi","radius")}))
    return pd.DataFrame(requests), pd.DataFrame(checks)


def outcomes(df, out):
    g = ["cap", "method"]
    if (len(df) != 25344 or df.duplicated(KEY+["method"]).any()
            or df.id.nunique() != len(df) or set(df.method) != set(METHODS)
            or set(df.seed) != set(range(START, START+DRAWS)) or set(df.cap) != set(CAPS)
            or not df.groupby(KEY).size().eq(len(METHODS)).all()
            or not df.groupby(["seed", *g]).size().eq(12).all()
            or not df.groupby(KEY).truth.agg(np.ptp).lt(1e-11).all()
            or (df.spent > df.budget).any()):
        raise ValueError("Unmatched point requests")
    means = df.groupby(g).agg(requests=("loss", "size"), mae=("loss","mean"),
        bias=("signed","mean"), rmse=("signed", lambda s: np.sqrt((s*s).mean())),
        spent=("spent","mean"), gold=("gold","mean"), outside=("outside","sum")).reset_index()
    panel = df.groupby([*PANEL, *g]).loss.mean().reset_index()
    panel["rank"] = panel.groupby([*PANEL,"cap"]).loss.rank(method="min")
    panel["minimum"] = (panel["rank"] == 1).astype(int)
    means = means.merge(panel.groupby(g).minimum.sum().rename("panel_minima").reset_index(), on=g)
    means["rank"] = means.groupby("cap").mae.rank(method="min")
    save(means.sort_values(["cap","rank"]), out, "summary")
    save(panel, out, "panels")
    paired = df.groupby(["seed",*g]).loss.mean().unstack()
    contrasts = pd.DataFrame({(a,b,c): (paired[a]-paired[b]).xs(c, level="cap")
                    for a,b in combinations(METHODS, 2) for c in CAPS})
    contrasts.columns.names = ["method","base","cap"]
    if contrasts.shape != (64,165) or contrasts.isna().any().any():
        raise ValueError("Incomplete point comparison")
    save(intervals(contrasts), out, "mae_contrasts")


def schedules(df, checks, out):
    a = checks.merge(df[["id","seed","method","cap","spent"]], on="id", validate="many_to_one")
    g = ["method","cap","epsilon"]
    if (len(a) != 152064 or a.duplicated(["id","epsilon","looks"]).any()
            or set(a.epsilon) != set(EPS) or set(a.looks) != {1,5} or a.tariff.max() > CAP
            or (a.tariff != a.spent + C[0]*a["sample"]).any()
            or not a.groupby(["looks", *g]).size().eq(768).all()):
        raise ValueError("Unmatched audits or cost")
    for suffix, fields in [("", g), ("_totals", ["epsilon"])]:
        tab = a.groupby(["looks", *fields]).agg(requests=("id","size"),returns=("success","sum"),
               misses=("misses","sum"),spent=("tariff","mean"))
        save(tab.reset_index(), out, "schedule"+suffix)
    a["return_pp"] = 100*a.success
    pivot = a.pivot(index=["id","seed",*g], columns="looks", values=["return_pp","tariff"])
    delta = pivot.xs(1,axis=1,level="looks") - pivot.xs(5,axis=1,level="looks")
    discordant = pd.DataFrame(dict(one_only=delta.return_pp>0, five_only=delta.return_pp<0))
    save(discordant.groupby(g).sum().reset_index(), out, "discordant")
    for field in ("return_pp", "tariff"):
        mat = delta[field].groupby(["seed", *g]).mean().unstack(g)
        if mat.shape != (64,99):
            raise ValueError("Incomplete schedule comparison")
        save(intervals(mat), out, "schedule_"+field+"_contrasts")


def run(out):
    data, receipt = pools()
    if receipt != json.loads((REC/"records"/"input_check.json").read_text()):
        raise ValueError("Archive mismatch")
    out.mkdir(parents=True, exist_ok=False)
    prior = EST/"results"
    old = pd.read_csv(prior/"requests.csv.gz")
    previous = [pd.read_csv(prior/f"audit_{looks}.csv.gz") for looks in (1,5)]
    req, checks = controls(EST/"ledgers", data, len(old))
    refs = old.set_index("id").loc[req.uniform_id].reset_index(drop=True)
    if (len(req) != 4608 or not refs.method.eq("uniform").all()
            or not (refs[KEY+["spent","gold"]]==req[KEY+["spent","gold"]]).all().all()
            or not np.allclose(refs.estimate, req.sample_mean, atol=1e-11, rtol=0)):
        raise ValueError("Unmatched archive indices")
    save(req, out, "requests", True)
    save(checks, out, "audits", True)
    df = pd.concat([old, req], ignore_index=True)
    outcomes(df, out)
    schedules(df, pd.concat([*previous, checks], ignore_index=True), out)
    print("Matched 25,344 estimates, 152,064 checks, 165 MAE and two 99-cell schedule families.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
