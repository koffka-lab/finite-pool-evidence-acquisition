"""Build focused manuscript displays from authenticated saved numerical records.

The older synthetic/RE1 results are authenticated original summary records.
OpenRCA2 criterion tables are recomputed from saved final predictions by the
separate diagnostics analysis before this formatter is called. No model fits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_table(path, caption, label, columns, header, body, tabsep="3pt"):
    content = [r"\begin{table}[t]", r"\centering\small",
               r"\setlength{\tabcolsep}{" + tabsep + "}",
               r"\caption{" + caption + "}", r"\label{" + label + "}",
               r"\begin{tabular}{" + columns + "}", r"\toprule", header,
               r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
               r"\end{table}"]
    Path(path).write_text("\n".join(content) + "\n")


def build(inputs, diagnostics, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((inputs / "ORIGINAL_NUMERICAL_INPUTS.json").read_text())
    for name, entry in manifest.items():
        actual = hashlib.sha256((inputs / name).read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"Original numerical input changed: {name}")

    data = rows(inputs / "original_synthetic_policy_results.csv")
    lookup = {(r["cell_id"], r["selected_role"]): r for r in data}
    lines = []
    for cell in sorted({r["cell_id"] for r in data}):
        sigma, task, cap = cell.split("_")
        sigma = float(sigma[1:].replace("p", "."))
        cap = float(cap[1:].replace("p", "."))
        candidate, gold, pp = [lookup[cell, key] for key in
                               ("candidate", "empirical_gold", "matched_PPSSL")]
        ces = [float(r["cross_entropy_mean"]) for r in (candidate, gold, pp)]
        js = [float(r["primary_J_mean"]) for r in (candidate, gold, pp)]
        ce_cells = [f"{v:.4f}" for v in ces]
        minimum = min(ces)
        ce_cells = [r"\textbf{" + text + "}" if value == minimum else text
                    for text, value in zip(ce_cells, ces)]
        lines.append(f"{sigma:.2f} & {task.capitalize()} & {100*cap:g}\\% & "
                     + " & ".join(ce_cells)
                     + f" & {js[1]-js[0]:.1f} & {js[2]-js[0]:.1f} " + r"\\")
    write_table(output / "synthetic_results_table.tex",
        "Earlier independent 80-world prediction study with its original two-stage "
        "PP--SSL selection. All eight primary conditions are retained. Positive "
        "savings favor the candidate. $J$ includes evaluated-recipe acquisition, "
        "execution CPU and logical communication; it is not the cost of the entire "
        "development search.", "tab:synthetic-confirmed", "llrrrrrr",
        r"SD & Task & Cap & Candidate CE & Gold CE & PP--SSL CE & "
        r"\shortstack{$J$ saved\\vs gold} & \shortstack{$J$ saved\\vs PP--SSL} \\", lines)

    data = rows(inputs / "original_recorded_all_arms.csv")
    print_roles = ("candidate", "gold_empirical_public", "gold_empirical_uniform",
                   "ppssl_public", "ppssl_uniform")
    actual_roles = {r["role"] for r in data}
    if not set(print_roles).issubset(actual_roles):
        # The frozen source uses these names for the two allocation controls.
        possible = sorted(actual_roles)
        raise ValueError(f"RE1 role names require explicit mapping: {possible}")
    lookup = {(r["view"], r["ontology"], r["role"]): r for r in data
              if r["system"] == "RE1" and float(r["budget_fraction"]) == .4}
    lines = []
    for view in ("broad", "service"):
        for task in ("coarse", "fine"):
            group = [lookup[view, task, role] for role in print_roles]
            js = [float(r["primary_shadow_expenditure"]) for r in group]
            ce = " & ".join(f"{float(r['test_ce']):.4f}" for r in group)
            lines.append(f"RE1 & {view}/{task} & {ce} & {min(js[1:])-js[0]:.2f} " + r"\\")
    write_table(output / "recorded_transfer_primary_table.tex",
        "Frozen RE1 primary transfer results: mean native-task cross-entropy over "
        "thirty acquisitions. GP/GU denote public/uniform gold allocation; PP/PU "
        "denote public/uniform allocation for the development-selected PP--SSL "
        "control. The candidate reserves one trusted-label tariff. "
        "$\\min\\Delta J$ is the smallest comparator-minus-candidate expenditure "
        "among the four references, with $J=c+10u+10^{-6}b$. These are descriptive "
        "mean comparisons, not simultaneous loss-and-cost confidence statements.",
        "tab:frozen-native-transfer", "llrrrrrr",
        r"System & View/task & Candidate & GP & GU & PP & PU & $\min\Delta J$\\", lines)

    data = rows(diagnostics / "MCDM_HELDOUT_CRITERIA_PANELS.csv")
    lookup = {(r["system"], r["view"], r["task"], r["selector"]): r for r in data}
    lines_ce, lines_criteria = [], []
    for system, view, task in sorted({k[:3] for k in lookup}):
        ref, primary, mcdm = [lookup[system, view, task, role]
                              for role in ("reference", "guarded", "mcdm")]
        ce = [float(r["mean_ce"]) for r in (ref, primary, mcdm)]
        lines_ce.append(f"{system} & {view} & {task} & {ce[0]:.6f} & "
            f"{ce[1]:.6f} & {ce[0]-ce[1]:+.6f} & {ce[2]:.6f} & {ce[0]-ce[2]:+.6f} " + r"\\")
        gains = [float(ref[k])-float(r[k])
                 for k in ("worst_namespace_ce", "namespace_sd") for r in (primary, mcdm)]
        lines_criteria.append(f"{system} & {view.removesuffix('32')} & {task} & "
                              + " & ".join(f"{v:+.6f}" for v in gains) + r" \\")
    write_table(output / "openrca2_frozen_ce.tex",
        "Reserved OpenRCA2 classification results over all twelve panels. Values "
        "average the three independently paid and selected seeds. The guarded "
        "minimum-CE selector is primary and MCDM is secondary; both use the same "
        "complete reference. Positive $\\Delta$ denotes reference-minus-selector "
        "CE. Every pipeline has a standalone tariff of 4,600 units per seed.",
        "tab:openrca2-frozen-ce", "lllrrrrr",
        r"System & View & Task & Ref. CE & Primary CE & $\Delta$ CE & MCDM CE & $\Delta$ CE \\", lines_ce)
    write_table(output / "revision_mcdm_criteria.tex",
        "Preference-specific TEST outcomes from the original frozen selectors. "
        "Positive values are reference-minus-selector improvements. Within each "
        "acquisition seed, worst loss and sample SD are calculated across TEST "
        "namespace means; the three values are then averaged. These are descriptive, "
        "dependent panel outcomes.", "tab:revision-mcdm-criteria", "lllrrrr",
        r"System & View & Task & \multicolumn{2}{c}{Worst CE gain} & "
        r"\multicolumn{2}{c}{Namespace SD gain} \\" + "\n"
        r" & & & Primary & MCDM & Primary & MCDM \\", lines_criteria, "4pt")

    data = json.loads((diagnostics / "SAVED_DIAGNOSTICS.json").read_text())
    resources = data["resources"]
    lines = []
    for label, name in (("Anchor and teacher search", "A_shared_reference_search"),
                         ("Normalized scalar search", "B_scalar_reference"),
                         ("Literal PPI search", "B_PPI_reference"),
                         ("Directional increment search", "B_directional_increment")):
        row = resources["paid_CV/" + name]
        lines.append(f"{label} & {row['fits']:,} & {row['cpu_seconds']:.3f} & "
                     f"{row['optimizer_wall_seconds']:.3f} " + r"\\")
    final = [v for k,v in resources.items() if k.startswith("final_refit/")]
    lines.extend([r"\midrule", f"All selected final refits & {sum(r['fits'] for r in final):,} & "
        f"{sum(r['cpu_seconds'] for r in final):.3f} & "
        f"{sum(r['optimizer_wall_seconds'] for r in final):.3f} " + r"\\"])
    write_table(output / "revision_selector_resources.tex",
        "Recorded solver computation for all 36 original OpenRCA2 paid-CV jobs. "
        "Four output transformations reuse each fit. Stage A is shared by the "
        "reference and structured selectors. The directional row is additional "
        "search; both primary and MCDM selectors use it.",
        "tab:revision-selector-resources", "lrrr",
        r"Component & Actual fits & CPU seconds & Solver wall sum \\", lines)
    print(json.dumps({"tables_written": 5, "output": str(output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.inputs, args.diagnostics, args.output)
