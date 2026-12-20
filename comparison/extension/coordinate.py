"""Compare the M00 projection against all complete point procedures, by world."""
from pathlib import Path
import csv
import argparse
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(731220001, 731220065))
CAPS = (.10, .25)
METHODS = ("dictionary", "capped", "gold_srs", "multippi",
           "validated", "amppi", "ppat", "ppat_minimal")


def read(path, matrix):
    records = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            s, cap = int(r["seed"]), float(r["cap"])
            if not matrix and r["method"] in ("pooled", "local"):
                continue
            key = (s, cap) if matrix else (s, cap, r["method"])
            if key in records or int(r["success" if matrix else "returned"]) != 1:
                raise ValueError(f"Duplicate or missing return at {key}")
            y = float(r["target" if matrix else "truth"])
            cost = float(r["tariff_pct" if matrix else "spent_pct"])
            err = abs(float(r["estimate"]) - y)
            if not (0 <= cost <= 100*cap + 1e-8 and abs(err-float(r["abs_error"])) < 1e-10):
                raise ValueError(key)
            records[key] = (y, err, cost, float(r["max_client_pct"]))
    if len(records) != len(SEEDS)*len(CAPS)*(1 if matrix else len(METHODS)):
        raise ValueError("Incomplete design")
    return records


def compute(matrix, controls, out):
    m, p = read(matrix, True), read(controls, False)
    rows, data = [], []
    for cap in CAPS:
        y, e, cost, local = np.array([m[s, cap] for s in SEEDS]).T
        for method in METHODS:
            yp, ep, cp, lp = np.array([p[s, cap, method] for s in SEEDS]).T
            if not np.allclose(y, yp, atol=1e-12, rtol=0) or max(lp) > 100*cap+1e-8:
                raise ValueError(method)
            data.append(ep - e)
            rows.append(dict(cap=cap, control=method, n=len(y),
                             centered_within_local=int((local <= 100*cap+1e-8).sum()),
                             max_centered_client_pct=max(local), centered_cost_pct=cost.mean(),
                             control_cost_pct=cp.mean(), centered_mae=e.mean(), control_mae=ep.mean(),
                             control_minus_centered=(ep-e).mean()))
    differences = np.array(data).T
    # Common resampled worlds across the entire 16-contrast family.
    rng = np.random.default_rng(731220976)
    weights = rng.multinomial(len(SEEDS), np.full(len(SEEDS), 1/len(SEEDS)), size=20000)
    estimates = weights @ differences / len(SEEDS)
    se = estimates.std(axis=0, ddof=1)
    if min(se) < 1e-14:
        raise ValueError("Degenerate contrast")
    critical = np.quantile(np.abs((estimates-differences.mean(axis=0))/se).max(axis=1), .95)
    for r, half in zip(rows, critical*se):
        r.update(lower=r["control_minus_centered"]-half, upper=r["control_minus_centered"]+half)
    with out.open("x", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix", type=Path, default=HERE/"matrix/results/projection.csv")
    parser.add_argument("--controls", type=Path, default=HERE/"scalar/results/worlds.csv")
    args = parser.parse_args()
    compute(args.matrix, args.controls, args.output)
