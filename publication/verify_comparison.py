"""Check all numerical cells in Tables 3–6 in the modular and flat article sources."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import csv
import json
import re

BASE = Path(__file__).resolve().parents[1]/"comparison"
PAPER = BASE/"paper"
EXT = BASE/"extension"


def read(rel):
    with (EXT/rel).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def one(data, **keys):
    subset = [r for r in data if all(r[k]==v for k,v in keys.items())]
    if len(subset)!=1:
        raise ValueError((keys,len(subset)))
    return subset[0]


def expected():
    matrix = read("matrix/results/cells.csv")
    for rule, name in [("adaptive","Adaptive"),("effecxtive","EffECXtive"),
                       ("fixed","Fixed limit"),("first","First affordable"),("gold","Trusted only")]:
        row = []
        for task in ("coarse","fine"):
            for cap in ("0.1","0.25"):
                r = one(matrix, policy=rule, task=task, radius="0.1", cap=cap)
                if r["returns"]!="64" or r["misses"]!="0":
                    raise ValueError(r)
                row.append(f'{float(r["mean_cost_pct"]):.3f}')
            row.append(f'{float(r["mean_error"]):.4f}'.lstrip("0"))
        yield "matrix", name, row
    real = read("real/results/cells.csv")
    for mode, price, name in [
        ("learned","base","Learned reports"), ("matched","base","Matched dictionary"),
        ("matched","reversal","Price reversal"), ("matched","surge",r"Fourfold weak prices, 25\% cap"),
        ("shift10","base",r"10\% shift to zero"), ("shift35","base",r"35\% shift to zero"),
        ("case","base","Same-case dependence"), ("batch","base","Batch dependence")
    ]:
        q = dict(solver="centered", mode=mode, price=price, cap="0.25" if price=="surge" else "0.5")
        a,f,g = (one(real, arm=arm, **q) for arm in ("adaptive","fixed","gold"))
        if any(i["returns"]!="64" for i in (a,f,g)) or g["missed"]!="0":
            raise ValueError(q)
        yield "holdout", name, [f'{float(i["tariff_pct"]):.2f}' for i in (a,f)] + [
            f'{float(a["mean_error"]):.4f}'.lstrip("0"), a["missed"]]
    scalar = read("scalar/results/outcomes.csv")
    estimates = read("coordinate.csv")
    for m, name in [
        ("adaptive","Centered A"), ("capped","Capped projection"), ("dictionary","Dictionary pilot"),
        ("gold_srs","Uniform gold"), ("multippi","MultiPPI"), ("validated","MultiPPI, dual solver"),
        ("amppi","AM-PPI"), ("ppat","PPAT"), ("ppat_minimal","PPAT, one-proxy pilot")
    ]:
        row = []
        for cap in ("0.1","0.25"):
            if m=="adaptive":
                r = one(estimates, cap=cap, control="dictionary")
                if r["centered_within_local"]!="64":
                    raise ValueError(r)
                cost, error = r["centered_cost_pct"],r["centered_mae"]
            else:
                r = one(scalar, cap=cap, method=m)
                if r["returns"]!="64":
                    raise ValueError(r)
                cost, error = r["spent_pct"], r["mae"]
            row.extend([f"{float(cost):.2f}", f"{float(error)*1000:.3f}"])
        yield "scalar", name, row
    for subdir, value, rules in [
        ("simple/results","mae",[
            ("difference","Difference"),("regression","Regression"),
            ("finite_crossppi","Finite-population Cross-PPI"),("wang_crossppi","Cross-PPI"),
            ("uniform","Uniform verification"),("calibrated","Pilot correction"),
            ("multippi","MultiPPI"),("multippi_dual","MultiPPI, dual solver"),
            ("amppi","AM-PPI"),("ppat","PPAT"),("ppat_lean","PPAT, one proxy")]),
        ("label/analysis","error_pct",[
            ("uncertainty_verify","Uncertainty"),("local_margin","Local margin"),
            ("chase","CHASe"),("label_uniform","Uniform + logistic"),("calm_ts","CALM-TS"),
            ("salient","SALIENT"),("fusion","Dual-view fusion"),("public","Public view"),
            ("proxy","Proxy view")])
    ]:
        data = read(f"incidents/{subdir}/summary.csv")
        for method, name in rules:
            yield "incident", name, [f'{float(one(data, cap=c, method=method)[value]):.3f}'
                                     for c in ("0.25","0.4","0.6")]


def main():
    with ZipFile(PAPER/"KAIS_sources.zip") as archive:
        if archive.testzip() is not None:
            raise ValueError("Bad archive")
        flat = archive.read("manuscript.tex").decode()
    with ZipFile(PAPER/"KAIS_manuscript_sources.zip") as main, ZipFile(PAPER/"KAIS_sources.zip") as both:
        if set(main.namelist()) != set(both.namelist()) - {"supplement.tex"}:
            raise ValueError("One-root archive inventory")
        if any(main.read(f) != both.read(f) for f in main.namelist()):
            raise ValueError("One-root archive differs")
    if (PAPER/"ESM_1.pdf").read_bytes() != (PAPER/"supplement.pdf").read_bytes():
        raise ValueError("Online Resource 1 mismatch")
    counts = {}
    for category, name, numbers in expected():
        source = (PAPER/(category+"_results.tex")).read_text()
        line = " & ".join([name]+numbers)+r"\\"
        for s in (source,flat):
            plain = re.sub(r"\\textbf\{([.0-9]+)\}",r"\1",s)
            if plain.splitlines().count(line)!=1:
                raise ValueError(f"Expected exactly once in {category}: {line}")
        counts[category] = counts.get(category,0)+len(numbers)
    if counts != dict(matrix=30,holdout=32,scalar=36,incident=60):
        raise ValueError(counts)
    print("Verified", sum(counts.values()), "table entries in both versions", counts)
    builds = json.loads((PAPER/"build_report.json").read_text())
    for name in ("manuscript","supplement"):
        data = builds[name]
        if data["issues"] or sha256((PAPER/(name+".pdf")).read_bytes()).hexdigest()!=data["sha256"]:
            raise ValueError(name)
        print(name, data["pages"], "pages", data["references"], "references", data["sha256"])


if __name__=="__main__":
    main()
