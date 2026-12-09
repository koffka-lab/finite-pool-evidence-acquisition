"""Frozen-family saved-output analysis; no acquisition, fitting or selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_joint_ppssl as run


def simultaneous(matrix, indices):
    means = matrix.mean(axis=0)
    se = matrix.std(axis=0, ddof=1) / np.sqrt(len(matrix))
    valid = se > 0
    maxima = []
    for start in range(0, len(indices), 500):
        sampled = matrix[indices[start:start + 500]].mean(axis=1)
        if valid.any():
            maxima.extend(np.max(np.abs(sampled[:, valid] - means[valid]) / se[valid], axis=1).tolist())
        else:
            maxima.extend([0.] * len(sampled))
    critical = float(np.quantile(maxima, .95, method="higher"))
    intervals = [None if not valid[k] else [float(means[k] - critical * se[k]),
                                           float(means[k] + critical * se[k])]
                 for k in range(matrix.shape[1])]
    return critical, intervals, [int(k) for k in np.flatnonzero(~valid)]


def fmt_interval(interval, digits=6):
    if interval is None:
        return "constant; no interval"
    return f"[{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]"


def main():
    parser = argparse.ArgumentParser(parents=[run._location_parser])
    parser.add_argument("--output", type=Path, help="Destination for regenerated tables/report; frozen inputs remain in the bundle or --output-root record directory.")
    arguments = parser.parse_args()
    cfg = run.load_config("confirmation")
    directory = run.ROOT / "confirmation"
    manifest = json.loads((directory / "manifest.json").read_text())
    if not manifest["complete"] or manifest["configuration_sha256"] != cfg["_sha"]:
        raise ValueError("Complete frozen confirmation required")
    if run.sha(directory / "all_rows.json.gz") != manifest["all_rows_sha256"]:
        raise ValueError("Saved outcomes changed")
    data = pd.DataFrame(run.read_gzip(directory / "all_rows.json.gz"))
    if len(data) != 2560 or sorted(data.seed.unique()) != cfg["seeds"]:
        raise ValueError("All prespecified independent worlds required")
    contrasts, primary_vectors, mixtures, mixture_vectors, sensitivity, paired_rows = [], [], [], [], [], []
    for cell in sorted(data.cell_id.unique()):
        part = data[data.cell_id == cell]
        candidate = part[part.selected_role == "candidate"].set_index("seed").sort_index()
        if len(candidate) != 80:
            raise ValueError("Incomplete candidate vector")
        for role in ["empirical_gold", "joint_PPSSL"]:
            reference = part[part.selected_role == role].set_index("seed").sort_index()
            if not candidate.index.equals(reference.index):
                raise ValueError("Unpaired comparison")
            loss = (candidate.cross_entropy - reference.cross_entropy).to_numpy()
            cost = (candidate.primary_J - reference.primary_J).to_numpy()
            primary_vectors.extend([loss, cost])
            for seed, a, b in zip(candidate.index, candidate.to_dict("records"), reference.to_dict("records")):
                paired_rows.append({"seed": int(seed), "cell_id": cell, "reference": role,
                    **{"candidate_" + k: a[k] for k in ["cross_entropy", "primary_J", "expenditure", "complete_process_seconds", "complete_elapsed_seconds", "complete_logical_bytes"]},
                    **{"reference_" + k: b[k] for k in ["cross_entropy", "primary_J", "expenditure", "complete_process_seconds", "complete_elapsed_seconds", "complete_logical_bytes"]},
                    "CE_difference": a["cross_entropy"] - b["cross_entropy"],
                    "J_difference": a["primary_J"] - b["primary_J"]})
            record = {"cell_id": cell, "reference": role,
                "candidate_CE": float(candidate.cross_entropy.mean()), "reference_CE": float(reference.cross_entropy.mean()),
                "mean_CE_difference": float(loss.mean()),
                "relative_CE_improvement_percent": float(-100 * loss.mean() / reference.cross_entropy.mean()),
                "candidate_J": float(candidate.primary_J.mean()), "reference_J": float(reference.primary_J.mean()),
                "mean_J_difference": float(cost.mean()),
                "relative_J_improvement_percent": float(-100 * cost.mean() / reference.primary_J.mean()),
                "CE_positive_gain_worlds": int((loss < 0).sum()), "CE_exact_tie_worlds": int((loss == 0).sum()),
                "CE_adverse_worlds": int((loss > 0).sum()),
                "loss_paired_worlds": loss.tolist(), "J_paired_worlds": cost.tolist(),
                "candidate_rounds": int(candidate.iloc[0]["rounds"]), "reference_rounds": int(reference.iloc[0]["rounds"]),
                "reference_source": None if role == "empirical_gold" else int(reference.iloc[0].source),
                "reference_pilot": None if role == "empirical_gold" else int(reference.iloc[0].pilot_n),
                "reference_ratio": None if role == "empirical_gold" else float(reference.iloc[0].unlabeled_ratio),
                "reference_multiplier": None if role == "empirical_gold" else float(reference.iloc[0].multiplier),
                "candidate_multiplier": float(candidate.iloc[0].multiplier)}
            for metric in ["accuracy", "macro_recall", "macro_f1", "brier", "ece_10_bins"]:
                record["mean_" + metric + "_difference"] = float((candidate[metric] - reference[metric]).mean())
            contrasts.append(record)
            for seconds in cfg["price_grid"]["process_seconds"]:
                for byte_price in cfg["price_grid"]["logical_bytes"]:
                    difference = candidate.expenditure - reference.expenditure
                    difference = difference + seconds * (candidate.complete_process_seconds - reference.complete_process_seconds)
                    difference = difference + byte_price * (candidate.complete_logical_bytes - reference.complete_logical_bytes)
                    sensitivity.append({"cell_id": cell, "reference": role, "process_second_price": seconds,
                                        "logical_byte_price": byte_price, "mean_cost_difference": float(difference.mean())})
        zero = part[part.selected_role == "candidate_zero_mixture"].set_index("seed").sort_index()
        if not candidate.index.equals(zero.index):
            raise ValueError("Unpaired mixture ablation")
        for field in ["expenditure", "paid_gold", "tool_calls", "acquisition_process_seconds", "rounds"]:
            if not np.array_equal(candidate[field].to_numpy(), zero[field].to_numpy()):
                raise ValueError("Same-bank/checkpoint mechanism control changed " + field)
        difference = (candidate.cross_entropy - zero.cross_entropy).to_numpy()
        mixture_vectors.append(difference)
        mixtures.append({"cell_id": cell, "candidate_CE": float(candidate.cross_entropy.mean()),
            "zero_mixture_CE": float(zero.cross_entropy.mean()), "mean_CE_difference": float(difference.mean()),
            "relative_CE_improvement_percent": float(-100 * difference.mean() / zero.cross_entropy.mean()),
            "positive_gain_worlds": int((difference < 0).sum()), "adverse_worlds": int((difference > 0).sum()),
            "paired_worlds": difference.tolist(), "multiplier": float(candidate.iloc[0].multiplier),
            "rounds": int(candidate.iloc[0]["rounds"]), "same_bank_and_checkpoint_verified": True})
    matrix = np.asarray(primary_vectors).T
    if matrix.shape != (80, 32):
        raise ValueError("Primary family changed")
    indices = np.random.default_rng(cfg["uncertainty"]["bootstrap_seed"]).integers(0, 80,
        size=(cfg["uncertainty"]["bootstrap_replicates"], 80))
    primary_critical, intervals, constant = simultaneous(matrix, indices)
    for j, record in enumerate(contrasts):
        record["CE_simultaneous_interval"] = intervals[2 * j]
        record["J_simultaneous_interval"] = intervals[2 * j + 1]
        record["mean_CE_gain"] = record["mean_CE_difference"] < 0
        record["mean_J_gain"] = record["mean_J_difference"] < 0
        record["simultaneous_joint_support"] = bool(intervals[2 * j] is not None and intervals[2 * j + 1] is not None
            and intervals[2 * j][1] < 0 and intervals[2 * j + 1][1] < 0)
    mixture_critical, mixture_intervals, mixture_constant = simultaneous(np.asarray(mixture_vectors).T, indices)
    for record, interval in zip(mixtures, mixture_intervals):
        record["CE_simultaneous_interval"] = interval
        record["mean_CE_gain"] = record["mean_CE_difference"] < 0
        record["simultaneous_support"] = bool(interval is not None and interval[1] < 0)
    summary = {"study": cfg["study"], "worlds": 80, "conditions": 8,
        "configuration_sha256": cfg["_sha"], "outcomes_sha256": run.sha(directory / "all_rows.json.gz"),
        "analyzer_sha256": run.sha(__file__), "primary_contrasts": contrasts,
        "primary_family_size": 32, "primary_critical_value": primary_critical,
        "primary_constant_coordinates": constant,
        "primary_mean_CE_gains": sum(r["mean_CE_gain"] for r in contrasts),
        "primary_mean_J_gains": sum(r["mean_J_gain"] for r in contrasts),
        "primary_simultaneous_joint_supported": sum(r["simultaneous_joint_support"] for r in contrasts),
        "mixture_contrasts": mixtures, "mixture_family_size": 8,
        "mixture_critical_value": mixture_critical, "mixture_constant_coordinates": mixture_constant,
        "mixture_mean_CE_gains": sum(r["mean_CE_gain"] for r in mixtures),
        "mixture_simultaneously_supported": sum(r["simultaneous_support"] for r in mixtures),
        "all_outcomes_retained": True,
        "uncertainty_scope": "Approximate simultaneous paired-world intervals within two separately declared families; no finite-sample coverage guarantee; zero-mixture tests incremental pilot weighting only."}
    out = arguments.output.resolve() if arguments.output else run.ROOT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    run.write_json(out / "summary.json", summary)
    pd.DataFrame(contrasts).to_csv(out / "primary_contrasts.csv", index=False)
    pd.DataFrame(mixtures).to_csv(out / "pilot_mixture_contrasts.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "resource_price_sensitivity.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out / "per_world_primary_comparisons.csv", index=False)
    coordinates = []
    for r in contrasts:
        for metric in ["CE", "J"]:
            interval = r[metric + "_simultaneous_interval"]
            coordinates.append({"cell_id": r["cell_id"], "reference": r["reference"], "metric": metric,
                "mean_difference": r["mean_" + metric + "_difference"],
                "simultaneous_lower": None if interval is None else interval[0],
                "simultaneous_upper": None if interval is None else interval[1]})
    pd.DataFrame(coordinates).to_csv(out / "all_32_primary_intervals.csv", index=False)
    metrics = ["cross_entropy", "expenditure", "paid_gold", "tool_calls", "acquisition_process_seconds", "acquisition_elapsed_seconds",
               "acquisition_logical_bytes", "new_replay_process_seconds", "new_replay_elapsed_seconds",
               "complete_process_seconds", "complete_elapsed_seconds", "complete_logical_bytes", "primary_J",
               "accuracy", "macro_recall", "macro_f1", "brier", "ece_10_bins"]
    resource = data.groupby(["cell_id", "selected_role", "rounds", "multiplier"], dropna=False)[metrics].mean().reset_index()
    resource.to_csv(out / "policy_resources_and_scores.csv", index=False)
    frozen_selection = json.loads((run.ROOT / "development" / "selection.json").read_text())["joint_selection"]
    development = pd.DataFrame(run.read_gzip(run.ROOT / "development" / "all_rows.json.gz"))
    selection_keys = ["cell_id", "recipe_id", "setting_id", "source", "pilot_n", "unlabeled_ratio", "multiplier", "rounds"]
    grid = development.groupby(selection_keys, dropna=False).agg(
        mean_ce=("cross_entropy", "mean"), mean_complete_cpu=("complete_process_seconds", "mean"),
        mean_acquisition=("expenditure", "mean"), mean_J=("primary_J", "mean"), worlds=("seed", "nunique")).reset_index()
    if len(grid) != 7920 or not (grid.worlds == 8).all():
        raise ValueError("Saved joint development grid is incomplete")
    selected_frame = grid.sort_values(["cell_id", "mean_ce", "mean_complete_cpu", "rounds", "setting_id"]).groupby("cell_id", sort=True).head(1)
    selected = selected_frame.to_dict("records")
    for chosen, locked in zip(selected, frozen_selection):
        if any(chosen[key] != locked[key] for key in ["cell_id", "setting_id", "rounds"]):
            raise ValueError("Recomputed joint selection disagrees with frozen selection")
    selected_frame.to_csv(out / "selected_joint_recipes.csv", index=False)
    lines = ["# Jointly selected PP-SSL: independent synthetic confirmation", "",
        "All eight conditions and all 80 independent worlds (8801–8880) are retained. Differences below are candidate minus reference; negative values favor the candidate. Original candidate/gold policies and the historical 7801–7880 study remain unchanged.", "",
        f"Primary mean CE gains: {summary['primary_mean_CE_gains']}/16. Primary assigned-cost gains: {summary['primary_mean_J_gains']}/16. Approximate simultaneous support for both: {summary['primary_simultaneous_joint_supported']}/16. The 32-coordinate critical value is {primary_critical:.6f}.", "",
        "## Joint development selection", "",
        "Every specified acquisition tuple was crossed with all five mixture multipliers and all eleven checkpoints before selection. The 18 tuples comprise all four sources with pilots 8/16 and ratios 1/4, plus source0/source1 with pilot4 and ratio2. The grid contains 7,920 condition-specific full recipes, scored over the same eight development worlds.", "",
        "| Condition | Source | Pilot | Ratio | Multiplier | Updates | Development CE |", "|---|---:|---:|---:|---:|---:|---:|"]
    for record in selected:
        lines.append(f"| {record['cell_id']} | {int(record['source'])} | {int(record['pilot_n'])} | {record['unlabeled_ratio']:g} | {record['multiplier']:g} | {int(record['rounds'])} | {record['mean_ce']:.6f} |")
    lines += ["", "## Complete primary results", "",
        "| Condition | Reference | Candidate CE | Reference CE | CE difference | Simultaneous 95% interval | Relative CE improvement | J difference | Simultaneous 95% interval |",
        "|---|---|---:|---:|---:|---|---:|---:|---|"]
    for record in contrasts:
        lines.append(f"| {record['cell_id']} | {record['reference']} | {record['candidate_CE']:.6f} | {record['reference_CE']:.6f} | {record['mean_CE_difference']:+.6f} | {fmt_interval(record['CE_simultaneous_interval'])} | {record['relative_CE_improvement_percent']:+.3f}% | {record['mean_J_difference']:+.3f} | {fmt_interval(record['J_simultaneous_interval'],3)} |")
    lines += ["", "## Same-bank pilot-mixture comparison", "",
        f"Mean CE gains occur in {summary['mixture_mean_CE_gains']}/8 conditions, with separate simultaneous support in {summary['mixture_simultaneously_supported']}/8. The eight-coordinate critical value is {mixture_critical:.6f}. These comparisons preserve acquired evidence, paid-label contributions and the selected checkpoint, and remove only the additional uniform-pilot mixture. Both use the same prescribed Gram-based step rule; the numerical step is recomputed for the resulting operator. The zero-mixture recipe is not separately retuned, so this is a local component comparison rather than a comparison against an optimal zero-mixture policy.", "",
        "| Condition | Candidate CE | Zero-mixture CE | Difference | Simultaneous 95% interval |", "|---|---:|---:|---:|---|"]
    for record in mixtures:
        lines.append(f"| {record['cell_id']} | {record['candidate_CE']:.6f} | {record['zero_mixture_CE']:.6f} | {record['mean_CE_difference']:+.6f} | {fmt_interval(record['CE_simultaneous_interval'])} |")
    lines += ["", "## Resources and interpretation", "",
        "Raw per-policy and per-world resources are retained separately from J = tariff +10 CPU seconds +10^-6 logical bytes. Acquisition clocks are counted once physically for a shared candidate bank, and included in both hypothetical standalone policy costs. World construction, scoring, serialization and driver orchestration are outside the method clock. The resource sensitivity file retains all fifteen declared conversions. These conversions are experimental accounting scenarios, not market prices.", "",
        "Development selection consumes its own research computation; confirmation policy costs do not hide that workload. Complete driver, acquisition and continuation records are in the manifests. Correlated clients, checkpoints and feature-noise conditions are never substituted for independent worlds. Neither the comparative results nor the pilot-mixture ablation supplies a certified moment radius or adaptive-iterate unbiasedness claim.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    tex = [r"\begin{table}[t]", r"\centering\small", r"\caption{New 80-world confirmation against jointly selected PP-SSL. Differences are candidate minus reference; brackets are approximate simultaneous 95\% intervals from all 32 primary CE/cost contrasts.}",
           r"\label{tab:joint-ppssl-confirmation}", r"\begin{tabular}{llrrl}", r"\toprule", r"Condition & Reference & Mean CE difference & Mean $J$ difference & CE interval \\", r"\midrule"]
    for record in contrasts:
        condition = record["cell_id"].replace("_", r"\_")
        label = "Gold" if record["reference"] == "empirical_gold" else "Joint PP-SSL"
        tex.append(f"{condition} & {label} & {record['mean_CE_difference']:+.6f} & {record['mean_J_difference']:+.2f} & ${fmt_interval(record['CE_simultaneous_interval'])}$ \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out / "joint_ppssl_table.tex").write_text("\n".join(tex))
    def condition_label(cell):
        sigma, task, budget = cell.split("_")
        return f"{float(sigma[1:].replace('p','.')):g}/{task[0].upper()}/{100*float(budget[1:].replace('p','.')):g}\\%"
    fragment = [r"\subsection{Joint reference selection and additional independent prediction evaluation}",
        r"\label{sec:revision-joint-ppssl}",
        "The additional study jointly selects the complete declared PP-SSL recipe on the original eight development worlds. Its 18 acquisition tuples contain all four sources with pilots 8 or 16 and sampling ratios 1 or 4, plus source 0 or 1 with pilot 4 and ratio 2. Crossing every tuple with five pilot-mixture multipliers and eleven checkpoints gives 1,152 acquired banks, 5,760 trajectories and 63,360 development scores. Selection minimizes mean development cross-entropy only after this complete grid. The original candidate and efficient-gold recipes remain unchanged.",
        "The selected references, implementation and analysis were then frozen before generating 80 new worlds, numbered 8801--8880. Every one of the eight original conditions is retained. The primary comparison contains 1,920 policy executions. Its 16 cross-entropy contrasts and 16 assigned-cost contrasts share 20,000 whole-world bootstrap resamples and one approximate simultaneous 95\\% family. The assigned resource conversion remains $J=c+10u+10^{-6}b$; raw tariff, computation and payload are retained separately.",
        f"Mean cross-entropy improves in {summary['primary_mean_CE_gains']} of the 16 comparisons and mean $J$ in {summary['primary_mean_J_gains']}; {summary['primary_simultaneous_joint_supported']} comparisons have favorable simultaneous bounds for both endpoints. Table~\\ref{{tab:revision-joint-ppssl-all}} retains every comparison, including any adverse or inconclusive result. These intervals are approximate and concern the complete frozen policies.",
        r"\begin{table}[t]", r"\centering\scriptsize",
        r"\caption{All new primary comparisons. Conditions are feature SD/task/reference cap, with C and F denoting coarse and fine tasks. Differences are candidate minus reference; negative values favor the candidate. All 32 intervals belong to the same approximate simultaneous 95\% family.}",
        r"\label{tab:revision-joint-ppssl-all}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{llrrrr}", r"\toprule",
        r"Condition & Reference & CE difference & CE interval & $J$ difference & $J$ interval \\", r"\midrule"]
    for r in contrasts:
        label = "Gold" if r["reference"] == "empirical_gold" else "Joint PP-SSL"
        fragment.append(f"{condition_label(r['cell_id'])} & {label} & {r['mean_CE_difference']:+.6f} & {fmt_interval(r['CE_simultaneous_interval'])} & {r['mean_J_difference']:+.2f} & {fmt_interval(r['J_simultaneous_interval'],2)} \\\\")
    fragment += [r"\bottomrule", r"\end{tabular}}", r"\end{table}",
        "A separate component comparison removes the extra uniform-pilot mixture while retaining the same acquired bank, paid-label contributions, original checkpoint and prescribed Gram-step rule. It adds 640 continuations and no acquisitions. The numerical safe step follows the resulting operator. The zero-mixture recipes are not separately retuned; this experiment measures the local mixture contribution, not the best attainable unmodified-bank learner or the entire calibration mechanism.",
        f"The mixture has lower mean loss in {summary['mixture_mean_CE_gains']} conditions, with favorable bounds in {summary['mixture_simultaneously_supported']} under the separate eight-coordinate simultaneous family (Table~\\ref{{tab:revision-pilot-mixture}}). The original 80-world study remains a distinct immutable evaluation, rather than being pooled with this new comparison.",
        r"\begin{table}[t]", r"\centering\small",
        r"\caption{Additional uniform-pilot mixture versus zero mixture on the same bank and checkpoint. Negative differences favor the selected nonzero mixture; intervals form a separate approximate simultaneous 95\% family.}",
        r"\label{tab:revision-pilot-mixture}", r"\begin{tabular}{lrrl}", r"\toprule",
        r"Condition & Multiplier & CE difference & CE interval \\", r"\midrule"]
    for r in mixtures:
        fragment.append(f"{condition_label(r['cell_id'])} & {r['multiplier']:g} & {r['mean_CE_difference']:+.6f} & {fmt_interval(r['CE_simultaneous_interval'])} \\\\")
    fragment += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    fragment_text = "\n".join(fragment)
    (out / "revision_joint_ppssl_results.tex").write_text(fragment_text)
    if not arguments.output:
        manuscript_result = run.ROOT / "results"
        manuscript_result.mkdir(parents=True, exist_ok=True)
        (manuscript_result / "revision_joint_ppssl_results.tex").write_text(fragment_text)
    brief = {k: v for k, v in summary.items() if k not in ("primary_contrasts", "mixture_contrasts")}
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
