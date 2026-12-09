"""Export the authenticated 80-world evaluation into the editorial working copy."""
from pathlib import Path
import ast
import csv
import shutil

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "reports/kais_historical_recycling_confirmation_20261208"
TARGET = ROOT.parent / "manuscript_revision_20261208"


def read_rows(name):
    with (SOURCE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def cell_parts(cell):
    sigma, task, budget = cell.split("_")
    return sigma[1:].replace("p", "."), task.capitalize(), f"{100*float(budget[1:].replace('p','.')):.0f}\\%"


def table(caption, label, columns, header, rows):
    return "\n".join([
        r"\begin{table}[t]", r"\centering\small\setlength{\tabcolsep}{3.5pt}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header + r" \\",
        r"\midrule", *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])


def export():
    for name in ("synthetic_results_table.tex", "synthetic_selected_design_table.tex", "synthetic_resources_table.tex"):
        shutil.copy2(SOURCE / name, TARGET / "tables" / name)
    result_table = TARGET / "tables/synthetic_results_table.tex"
    result_text = result_table.read_text().replace(r"\centering\small", r"\centering\small\setlength{\tabcolsep}{3.5pt}")
    result_text = result_text.replace("Proposed CE & Gold CE & PP-SSL CE & $J$ saved: gold & $J$ saved: PP-SSL", r"\shortstack{Proposed\\CE} & \shortstack{Gold\\CE} & \shortstack{PP-SSL\\CE} & \shortstack{$J$ saved\\vs gold} & \shortstack{$J$ saved\\vs PP-SSL}")
    result_table.write_text(result_text)
    shutil.copy2(SOURCE / "synthetic_confirmation_compact.pdf", TARGET / "figures" / "synthetic_confirmation_80_worlds.pdf")
    text = (SOURCE / "synthetic_confirmation_results.tex").read_text()
    text = text.replace(r"\section{Independent evaluation of the selected policies}", r"\subsection{Independent evaluation of the selected policies}")
    text = text.replace("shows every loss contrast and the observed relative resource savings.", "shows every loss contrast. Appendix~\\ref{app:confirmation-secondary} gives the numerical simultaneous bounds, complete resource sensitivity and secondary prediction endpoints.")
    text = text.replace("No minimum improvement percentage\nis imposed.", "The reported percentages are observed relative effects.")
    text += r"""

\input{tables/synthetic_results_table}
\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/synthetic_confirmation_80_worlds.pdf}
\caption{Paired reference-minus-candidate cross-entropy gains over 80 independent synthetic worlds. Bars are approximate simultaneous 95\% bootstrap intervals from the complete 32-coordinate family of loss and prespecified resource-cost contrasts. Every predefined loss contrast is shown. Positive values favor the proposed policy.}
\label{fig:synthetic-confirmation-new}
\end{figure}
"""
    (TARGET / "synthetic_confirmation_results.tex").write_text(text)

    scenarios = read_rows("all_price_scenarios.csv")
    prices = sorted({(float(r["time_weight"]), float(r["byte_weight"])) for r in scenarios})
    price_rows = []
    for time_weight, byte_weight in prices:
        group = [r for r in scenarios if float(r["time_weight"]) == time_weight and float(r["byte_weight"]) == byte_weight]
        differences = [float(r["mean_J_difference"]) for r in group]
        cells = sorted({r["cell_id"] for r in group})
        complete = sum(all(float(r["mean_J_difference"]) < 0 for r in group if r["cell_id"] == c) for c in cells)
        price_rows.append([f"{time_weight:.0f}", {0.0: "$0$", 1e-6: "$10^{-6}$", 1e-4: "$10^{-4}$"}[byte_weight], f"{sum(d < 0 for d in differences)}/16", f"{complete}/8", f"{max(differences):+.1f}"])
    (TARGET / "tables/synthetic_price_sensitivity.tex").write_text(table(
        "All 15 prespecified resource scenarios for the selected synthetic policies. Counts describe observed mean cost reductions; they are not new simultaneous significance tests. Every loss comparison uses the unchanged complete policy. The largest difference is the least favorable candidate-minus-reference cost contrast within the scenario.",
        "tab:synthetic-price-sensitivity", "rrrrr", r"$\eta_u$ & $\eta_b$ & Lower-cost comparisons & Complete cells & Largest $\Delta J$", price_rows))

    contrasts = read_rows("all_contrasts.csv")
    uncertainty_rows = []
    secondary_rows = []
    policies = {(r["cell_id"], r["selected_role"]): r for r in read_rows("policy_results.csv")}
    for row in contrasts:
        sigma, task, cap = cell_parts(row["cell_id"])
        ref = "Gold" if row["reference"] == "empirical_gold" else "PP-SSL"
        loss_ci = ast.literal_eval(row["loss_simultaneous_interval"])
        cost_ci = ast.literal_eval(row["J_simultaneous_interval"])
        uncertainty_rows.append([f"{sigma}/{task.lower()}/{cap}", ref,
            f"{float(row['loss_difference']):+.4f}", f"$[{loss_ci[0]:+.4f},{loss_ci[1]:+.4f}]$",
            f"$[{cost_ci[0]:+.1f},{cost_ci[1]:+.1f}]$"])
        candidate = policies[(row["cell_id"], "candidate")]
        reference = policies[(row["cell_id"], row["reference"])]
        differences = [float(candidate[metric + "_mean"]) - float(reference[metric + "_mean"]) for metric in ("accuracy", "macro_f1", "brier", "ece_10_bins")]
        secondary_rows.append([f"{sigma}/{task.lower()}/{cap}", ref, f"{100*differences[0]:+.2f}", f"{100*differences[1]:+.2f}", f"{differences[2]:+.4f}", f"{differences[3]:+.4f}"])
    (TARGET / "tables/synthetic_simultaneous_intervals.tex").write_text(table(
        "Complete primary simultaneous uncertainty family over 80 paired worlds. All differences are candidate minus reference, so negative loss and cost values favor the candidate. The family contains all 32 loss and primary-cost coordinates.",
        "tab:synthetic-simultaneous", "llrrr", r"Condition & Reference & $\Delta$ CE & CE interval & Primary $J$ interval", uncertainty_rows))
    (TARGET / "tables/synthetic_secondary_endpoints.tex").write_text(table(
        "Secondary mean differences over the same 80 worlds, candidate minus reference. Accuracy and macro-F1 are in percentage points; positive values favor the candidate. Negative Brier-score and ten-bin calibration-error differences favor the candidate. These descriptive comparisons do not extend the primary simultaneous inference family.",
        "tab:synthetic-secondary", "llrrrr", r"Condition & Reference & Accuracy & Macro-F1 & Brier & ECE", secondary_rows))


if __name__ == "__main__":
    export()
    print("Exported complete synthetic results, figure, settings, resources, uncertainty and sensitivity tables.")
