"""Format finite-policy and matched-direction comparisons from saved records."""
from __future__ import annotations
import argparse
import csv
import json
import re
from pathlib import Path


def finite(path, out):
    names = {
        "one_binary_gold": "One binary label; gold only",
        "one_binary_known_weak": "One binary label; known weak source",
        "two_case_unknown_channel_exact": "Two cases; unknown shared channel",
        "two_case_unknown_channel_approximate": "Two cases; approximate target",
        "two_case_cached_gold_continuation": "Cached first gold; continuation",
        "paid_reference_audit_interface": "Paid reference audit interface",
        "three_case_gold_approximate": "Three gold cases; approximate target",
    }
    data = json.loads(path.read_text())["rows"]
    lines = [r"\begin{table}[t]", r"\centering\small\setlength{\tabcolsep}{3pt}",
        r"\caption{All seven finite-policy comparisons at per-world failure allowance 0.1. Costs are expected incremental tariffs, with any fixed historical cache cost common to both policies. The analogue uses the executable method's restricted zero-defect, uniform-sampling, second-moment certificate rule. The common-policy optimum permits all legal randomized actions and exact risk evaluation.}",
        r"\label{tab:revision-finite-gaps}", r"\begin{tabular}{@{}p{.42\linewidth}rrrr@{}}",
        r"\toprule", r"Configuration & $\varepsilon$ & Analogue & Optimum & Ratio \\", r"\midrule"]
    for row in data:
        analogue = row["restricted_certificate_analogue"]["expected_incremental_cost"]
        optimum = row["exact_common_policy"]["expected_incremental_cost"]
        lines.append(f"{names[row['name']]} & {row['configuration']['epsilon']:g} & "
                     f"{analogue:.3f} & {optimum:.6f} & {analogue/optimum:.3f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out / "revision_finite_policy_gaps.tex").write_text("\n".join(lines) + "\n")


def directions(path, out):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = {"hs": "HS", "otel-demo": "OTel", "ts": "TS"}
    lines = [r"\begin{table}[t]", r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\caption{Complete primary post-evaluation direction comparison. Each CE averages three paid banks. R1--R3 are separately selected randomized menus with master seeds 202612081--202612083; they are never pooled. The last column is the mean randomized CE minus ontology CE. Positive values favor ontology. These are distinct fixed-teacher and fixed-output controls, rather than replacements for the original reserved predictions.}",
        r"\label{tab:matched-random-directions}", r"\begin{tabular}{lllrrrrr}", r"\toprule",
        r"System & View & Task & Ontology & R1 & R2 & R3 & Mean $\Delta$ \\", r"\midrule"]
    for row in rows:
        values = [float(row[key]) for key in ("ontology_ce", "rotation_202612081_ce", "rotation_202612082_ce", "rotation_202612083_ce")]
        lines.append(f"{names[row['system']]} & {row['view'].removesuffix('32')} & {row['task']} & "
            + " & ".join(f"{v:.6f}" for v in values)
            + f" & {float(row['ontology_advantage']):+.6f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out / "revision_direction_primary.tex").write_text("\n".join(lines) + "\n")


def certified_resources(path, out):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    lookup = {(r["policy"], int(r["epoch"])): r for r in rows}
    names = {"gold": "Gold", "fixed_family": "Fixed family", "fixed_cheap": "Fixed cheap",
             "fixed_medium": "Fixed medium", "fixed_deep": "Fixed deep", "shared": "Shared controller",
             "no_transfer": "No transfer", "no_weak_retention": "No weak retention",
             "covariance_rectifier": "Covariance rectifier"}
    lines = [r"\begin{table}[t]", r"\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{Certified-study resource means per requested decision, averaged over all 192 task/radius/world requests at each epoch, including infeasible requests. CPU is measured policy process time; payload is serialized simulated-interface data in KiB. Setup and orchestration are separate.}",
        r"\label{tab:revision-certified-resources}", r"\begin{tabular}{lrrrr}", r"\toprule",
        r" & \multicolumn{2}{c}{CPU seconds} & \multicolumn{2}{c}{Logical KiB} \\",
        r"Policy & Epoch 1 & Epoch 2 & Epoch 1 & Epoch 2 \\", r"\midrule"]
    for policy, name in names.items():
        a, b = lookup[policy, 0], lookup[policy, 1]
        lines.append(f"{name} & {float(a['mean_policy_cpu_seconds']):.4f} & "
            f"{float(b['mean_policy_cpu_seconds']):.4f} & "
            f"{float(a['mean_logical_payload_bytes'])/1024:.2f} & "
            f"{float(b['mean_logical_payload_bytes'])/1024:.2f} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out / "revision_certified_resources.tex").write_text("\n".join(lines) + "\n")


def certified_epochs(source, out):
    """Typeset the frozen renderer's cells without changing any value."""
    for epoch in (1, 2):
        text = (source / f"certified_epoch_{epoch}.tex").read_text()
        text = text.replace(r"\centering\scriptsize", r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}")
        text = text.replace("successful certifications/worlds;", "successful certifications out of 32;")
        text = text.replace("Caps are", "C/F denote coarse/fine tasks. Caps are")
        text = re.sub(r"(\d+)/32;", r"\1;", text)
        (out / f"certified_epoch_{epoch}.tex").write_text(text)


def joint_tables(source, out):
    """Extract complete generated table environments for the final page width."""
    text = source.read_text()
    tables = re.findall(r"\\begin\{table\}\[t\].*?\\end\{table\}", text, flags=re.S)
    if len(tables) != 2:
        raise ValueError("Expected both complete joint-confirmation tables")
    for i, table in enumerate(tables):
        if i == 0:
            table = table.replace(r"\resizebox{\textwidth}{!}{", r"\setlength{\tabcolsep}{2pt}" + "\n")
            table = table.replace(r"\end{tabular}}", r"\end{tabular}")
            table = table.replace("CE difference & CE interval & $J$ difference", r"$\Delta$ CE & CE interval & $\Delta J$")
        name = ("revision_joint_primary_table.tex", "revision_joint_mixture_table.tex")[i]
        (out / name).write_text(table + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finite-input", type=Path)
    parser.add_argument("--direction-input", type=Path)
    parser.add_argument("--certified-resources", type=Path)
    parser.add_argument("--certified-epochs", type=Path)
    parser.add_argument("--joint-tables", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.finite_input: finite(args.finite_input, args.output)
    if args.direction_input: directions(args.direction_input, args.output)
    if args.certified_resources: certified_resources(args.certified_resources, args.output)
    if args.certified_epochs: certified_epochs(args.certified_epochs, args.output)
    if args.joint_tables: joint_tables(args.joint_tables, args.output)


if __name__ == "__main__": main()
