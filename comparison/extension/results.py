"""Render the headline comparisons from the numerical records."""
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
names = dict(difference="Difference", regression="Regression", adaptive="Adaptive", effecxtive="EffECXtive", fixed="Fixed limit",
             first="First affordable", gold="Gold only", capped="Capped projection",
             dictionary="Dictionary pilot", multippi="MultiPPI", gold_srs="Uniform gold",
             validated="MultiPPI, dual solver", multippi_dual="MultiPPI, dual solver",
             amppi="AM-PPI", ppat="PPAT", ppat_minimal="PPAT, one proxy",
             ppat_lean="PPAT, one proxy", uniform="Uniform verification",
             calibrated="Pilot correction", wang_crossppi="Cross-PPI",
             finite_crossppi="Finite-population Cross-PPI", label_uniform="Uniform + logistic",
             uncertainty_verify="Uncertainty", calm_ts="CALM-TS", salient="SALIENT",
             chase="CHASe", local_margin="Local margin", fusion="Dual-view fusion",
             public="Public view", proxy="Proxy view")


def rows(path):
    with (HERE/path).open() as fp:
        return list(csv.DictReader(fp))


def interval(low, high):
    return "lower" if float(high) < 0 else "higher" if float(low) > 0 else "unclear"


def scorecard():
    print("""# What wins under each objective?

All comparisons use paid observations. A smaller error or a lower cost at equal service is preferable. The intervals below address sampling or acquisition variability on the indicated populations. They are approximate simultaneous 95% intervals within separate endpoint families. An unclear difference leaves the ranking unresolved. It does not establish equivalence.

## Full matrix at radius 0.10 and a 25% cap

All five rules served all 64 requests per task. Cost is the mean percentage of a trusted census. Error is the mean Frobenius norm of the estimation error. Differences are the named method's cost minus adaptive cost in census percentage points.

| Task | Rule | Cost | Error | Difference and interval | Adaptive cheaper / equal / costlier |
|---|---|---:|---:|---:|---:|""")
    pairs = {(r["task"],r["comparator"]):r for r in rows("matrix/results/contrasts.csv")
             if float(r["radius"])==.1 and float(r["cap"])==.25}
    for r in rows("matrix/results/cells.csv"):
        if float(r["radius"])!=.1 or float(r["cap"])!=.25:
            continue
        t,m = r["task"],r["policy"]
        if int(r["returns"])!=64:
            raise ValueError("Service changed")
        p = pairs.get((t,m))
        diff, counts = "Reference", "—"
        if p:
            diff = f'{float(p["joint_cost_pp"]):.4f}'
            if p["joint_cost_pp_low"]:
                diff += f' [{float(p["joint_cost_pp_low"]):.4f}, {float(p["joint_cost_pp_high"]):.4f}]'
            counts = f'{p["cheaper"]} / {p["tied"]} / {p["costlier"]}'
        print(f'| {t.title()} | {names[m]} | {float(r["mean_cost_pct"]):.3f} | {float(r["mean_error"]):.5f} | {diff} | {counts} |')
    print("""
Adaptive stopping beat the fixed limit and first affordable rule at this radius. EffECXtive tied on coarse tasks. The two adaptive rankings were unresolved on fine tasks. The first affordable rule and gold-only used identical purchases here. Gold had lower observed errors with intervals that included zero for the differences.

On [64 separate test worlds](retune/results/test.csv) after [selecting limits](retune/results/development.csv) on 16 development worlds, adaptive beat the selected fixed rule on all 64 pairs per resolution. It spent 1.022% versus 1.141% for coarse tasks and 3.771% versus 3.957% for fine tasks. Savings were 10.41% and 4.70%. The [simultaneous intervals](retune/results/contrasts.csv) compare each pair of rules conditional on the selection. The inherited 64 limit was also cheaper on average than the selected 56 on coarse tasks, with an inconclusive difference. Both limits were 64 for fine tasks.

At radius 0.05 and a 10% cap, first affordable served 16 fine requests, EffECXtive 12, fixed seven, adaptive six and gold none. At a 25% cap all four calibrated methods served 64. EffECXtive missed once when its confidence set excluded a true channel. [All 60 cells](matrix/results/cells.csv) and [48 paired comparisons](matrix/results/contrasts.csv) include failed bills and jointly served pairs.

## A single coordinate

The dictionary pilot achieved the lowest observed error under both caps. The centered controller spent only 0.989% of census to reach the full-matrix radius. The table compares coordinate MAE in thousandths. The assessment of the named alternative relative to centered adaptive uses a family of 16 paired differences.

| Rule | MAE at 10% | MAE at 25% | Error vs centered at 10% / 25% |
|---|---:|---:|---|
| Centered adaptive | 8.308 | 8.308 | Reference |""")
    coord = rows("coordinate.csv")
    for a,b in zip(coord[:8],coord[8:]):
        if a["control"]!=b["control"]:
            raise ValueError("Mismatched controls")
        status = " / ".join(interval(r["lower"], r["upper"]) for r in (a,b))
        print(f'| {names[a["control"]]} | {1000*float(a["control_mae"]):.3f} | {1000*float(b["control_mae"]):.3f} | {status} |')
    print("""
[All costs and paired intervals](coordinate.csv) use the same 64 worlds, with 128 successful centered returns. Under the original bound, strict local limits admitted 0/64 and 60/64. The separate capped projection reduces production when needed and can lose its guarantee. It beat all six sampling and proxy controls at 10%, with only uniform gold clearly behind it at 25%. The dictionary pilot beat it at both caps. See the [separate 14 comparisons](scalar/results/contrasts.csv).

## Recorded images

On one 1,280-image evaluation split, centered adaptive used 4.24% of census under learned sources compared with 4.65% for fixed and 18.83% for gold-only. Including the 517 training and pilot labels raised adaptive to 44.63%. Gold then cost less and was more accurate. The learned-source model lacks a justified conditional guarantee. Shared batch effects caused seven adaptive misses out of 64 and a 35% shift to zero caused 64. [Every scenario](real/results/cells.csv) includes both bounds and the charged totals.

## OpenRCA2

Each entry is a mean over 64 paired acquisition orders on 12 versions of the same 146 incidents. The last column describes whether the named method had lower or higher error than the reference named in the header, or an unclear difference, in increasing budget order. The rate family has 165 contrasts and the decision family 108. The new difference and regression controls were chosen after inspecting the same incident pool. Difference had the smallest mean rate error at 25% and 60%, regression at 40%. No interval among those two rules and finite-population Cross-PPI excluded zero. Uncertainty sampling beat every decision comparator at all three caps. The methods are adaptations on these data.
""")
    for title,folder,anchor,field,contrasts in [
        ("Error-rate MAE in percentage points","simple/results","finite_crossppi","mae","mae_contrasts"),
        ("Incorrect completed decisions in percent","label/analysis","uncertainty_verify","error_pct","contrasts")]:
        path = "incidents/"+folder+"/"
        vals = {(r["method"],float(r["cap"])):float(r[field]) for r in rows(path+"summary.csv")}
        if len(vals) != (33 if field == "mae" else 27):
            raise ValueError("Incomplete panel in "+path)
        # Check both halves of the main article's incident table.
        manuscript = (HERE.parent/"paper"/"incident_results.tex").read_text()
        for method in set(k for k,c in vals):
            raw = [f"{vals[method,c]:.3f}" for c in (.25,.4,.6)]
            raw = [r"\textbf{"+v+"}" if vals[method,c] == min(w for (_,d),w in vals.items() if d==c)
                   else v for v,c in zip(raw,(.25,.4,.6))]
            row = " & ".join([names[method]]+raw)+r"\\"
            if manuscript.splitlines().count(row) != 1:
                raise ValueError("Article row mismatch: "+row)
        if field != "mae" and any(vals[anchor,c] > v for (_,c),v in vals.items()):
            raise ValueError("Check winner in "+path)
        ci = {}
        for r in rows(path+contrasts+".csv"):
            m,b = r["method"],r.get("base",r.get("reference"))
            if anchor not in (m,b):
                continue
            lo,hi = float(r["lower"]),float(r["upper"])
            if anchor == m:
                m,lo,hi = b,-hi,-lo
            ci[m,float(r["cap"])] = interval(lo,hi)
        print("### "+title+"\n")
        print("| Method | 25% | 40% | 60% | Error vs "+names[anchor]+" |\n|---|---:|---:|---:|---|")
        caps = [.25,.4,.6]
        for m in sorted({k for k,c in vals},key=lambda k:sum(vals[k,c] for c in caps)):
            status = "Reference" if m==anchor else " / ".join(ci[m,c] for c in caps)
            print("| "+names[m]+" | "+" | ".join(f"{vals[m,c]:.3f}" for c in caps)+" | "+status+" |")
        print(f"\n[All paired comparisons]({path}{contrasts}.csv)\n")
    print("""### Matched mechanisms

* Local margin produced fewer incorrect decisions than the CHASe adaptation by 1.380, 2.527 and 2.528 percentage points at the three caps. The learners shared the same client structure.
* Fusion improved on the public view by 3.364, 3.238 and 2.394 points but trailed the proxy view by 1.238, 0.961 and 0.381 points with identical purchases. All nine paired intervals across these three comparisons excluded zero.
* At 40%, uncertainty and local margin each bought 58 trusted labels. The margin policy estimated prevalence more accurately (5.48 versus 9.21 points MAE). Five looks returned 313 versus 102 certificates out of 768 per method at radius 0.10.

### Follow-up after locking a prevalence estimate

A final look gives more returns across the numerical locks at radius 0.10 (14,169 versus 10,428 out of 25,344) at higher average cost (4,358.85 versus 4,270.96). The corresponding erroneous returns are eight and four. These are repeated dependent decisions. The guarantee concerns an erroneous return on a given request. It does not bound the fraction wrong among the returns. The labelers' follow-up certifies an aggregate fraction, never the individual predictions.

For the rates derived from completed decisions, the final look yielded 5,581 returns and 27 misses versus 3,855 and 16 at the same radius.

[Rate-estimate audits](incidents/simple/results/schedule_totals.csv) · [Classification audits](incidents/label/analysis/certificates.csv) · [4,096-draw sensitivity](incidents/est/results/stress.csv) · [Reproduction](README.md)""")


if __name__=="__main__":
    scorecard()
