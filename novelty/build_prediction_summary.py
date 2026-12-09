"""Render a compact main-text view of the unchanged independent prediction study."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "joint_ppssl/reports/policy_resources_and_scores.csv"


def main():
    rows = list(csv.DictReader(SOURCE.open()))
    lookup = {(r["cell_id"], r["selected_role"]): r for r in rows}
    cells = list(dict.fromkeys(r["cell_id"] for r in rows))
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{Independent prediction extension: all eight conditions and both references. Entries are percentage reductions in ratios of mean loss or mean tariff, with positive values favoring the candidate. C and F denote coarse and fine tasks. The complete simultaneous intervals and component resources appear in Supplement~\ref{S-sec:revision-joint-ppssl}.}",
        r"\label{tab:novelty-prediction-summary}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"SD/task/cap & CE vs gold & CE vs PP-SSL & Tariff vs gold & Tariff vs PP-SSL\\",
        r"\midrule",
    ]
    out = []
    cpu_higher = payload_higher = tariff_lower = 0
    for cell in cells:
        a = lookup[cell, "candidate"]
        gold = lookup[cell, "empirical_gold"]
        pp = lookup[cell, "joint_PPSSL"]
        parts = cell.split("_")
        label = parts[0][1:].replace("p", ".") + "/" + ("C" if parts[1] == "coarse" else "F") + "/" + str(round(100 * float(parts[2][1:].replace("p", ".")))) + r"\%"
        def gain(ref, name):
            return 100 * (float(ref[name]) - float(a[name])) / float(ref[name])
        vals = [gain(gold, "cross_entropy"), gain(pp, "cross_entropy"),
                gain(gold, "expenditure"), gain(pp, "expenditure")]
        lines.append(label + " & " + " & ".join(f"{x:.2f}" for x in vals) + r"\\")
        out.append({"cell": cell, "CE_reduction_vs_gold_percent": vals[0],
                    "CE_reduction_vs_joint_PPSSL_percent": vals[1],
                    "tariff_reduction_vs_gold_percent": vals[2],
                    "tariff_reduction_vs_joint_PPSSL_percent": vals[3]})
        for ref in (gold, pp):
            cpu_higher += float(a["complete_process_seconds"]) > float(ref["complete_process_seconds"])
            payload_higher += float(a["complete_logical_bytes"]) > float(ref["complete_logical_bytes"])
            tariff_lower += float(a["expenditure"]) < float(ref["expenditure"])
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (ROOT / "manuscript/tables/novelty_prediction_summary.tex").write_text("\n".join(lines) + "\n")
    receipt = {"source": str(SOURCE.relative_to(ROOT)), "comparisons": 16,
               "tariff_lower": tariff_lower, "CPU_higher": cpu_higher,
               "logical_payload_higher": payload_higher, "cells": out}
    (ROOT / "novelty/prediction_summary.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "cells"}))


if __name__ == "__main__":
    main()
