"""Publication-quality figures from complete saved summaries; no refitting."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"gold": "Gold", "fixed_family": "Fixed family", "fixed_cheap": "Fixed cheap",
          "fixed_medium": "Fixed medium", "fixed_deep": "Fixed deep", "shared": "Shared calibration",
          "no_transfer": "No calibration transfer", "no_weak_retention": "No weak retention",
          "covariance_rectifier": "Covariance rectifier"}


def certified(source, out):
    summary = json.loads(source.read_text())
    cells = summary["cells"]
    policies = list(LABELS)
    epsilons = [.05, .10, .20]
    lookup = {(r["task"], r["epoch"], r["epsilon"], r["policy"]): r for r in cells}
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.4), sharex=True, sharey=True)
    for epoch in range(2):
        for col, task in enumerate(("coarse", "fine")):
            ax = axes[epoch, col]
            values = np.array([[lookup[task, epoch, eps, policy]["successes"]
                                for eps in epsilons] for policy in policies])
            ax.imshow(values, cmap="Blues", vmin=0, vmax=summary["complete_worlds"], aspect="auto")
            for y, policy in enumerate(policies):
                for x, eps in enumerate(epsilons):
                    item = lookup[task, epoch, eps, policy]
                    cost = item["mean_successful_cost_fraction"]
                    cost_text = "—" if cost is None else f"{100*cost:.2f}%"
                    text = f"{item['successes']}/{item['worlds']}\n{cost_text}"
                    ax.text(x, y, text, ha="center", va="center", fontsize=8.8,
                            color="white" if values[y, x] >= .58*summary["complete_worlds"] else "#152536")
            ax.set_title(f"{task.capitalize()} task · epoch {epoch+1}", fontsize=11, pad=10)
            ax.set_xticks(range(3), ["0.05", "0.10", "0.20"])
            ax.set_yticks(range(len(policies)), [LABELS[p] for p in policies])
            if epoch == 1: ax.set_xlabel("Requested moment radius", labelpad=8)
            ax.tick_params(length=0, labelsize=9)
            for spine in ax.spines.values(): spine.set_visible(False)
    fig.suptitle("Certification success and expenditure", fontsize=16, x=.54, y=.98)
    fig.text(.54, .935, "32 new worlds · unchanged target across two tool epochs", ha="center", fontsize=10)
    fig.text(.02, .02,
        "Each cell: successful worlds / 32, then mean cumulative tariff among successful worlds as a percentage of trusted census.\n"
        "A dash means no successful certificate. Failed-run audit costs remain in the complete tables; they are not savings.\n"
        "Caps are 25% and 50%. The 0.05 allowance applies to each fixed policy/task/radius trajectory across both epochs.",
        fontsize=8.6, va="bottom")
    fig.subplots_adjust(left=.22, right=.98, top=.885, bottom=.12, wspace=.13, hspace=.25)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"certified_success_cost.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def joint(source, out):
    data = json.loads(source.read_text())
    rows = data["primary_contrasts"]
    cells = sorted({r["cell_id"] for r in rows})
    def label(cell):
        sd, task, cap = cell.split("_")
        return f"SD {float(sd[1:].replace('p','.')):.1f} · {task} · {100*float(cap[1:].replace('p','.')):g}% cap"
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.6), sharey=True)
    for ax, role, title in zip(axes, ("empirical_gold", "joint_PPSSL"), ("Against gold", "Against jointly selected PP-SSL")):
        items = {r["cell_id"]: r for r in rows if r["reference"] == role}
        ax.axvline(0, color="#7B8794", lw=1)
        for y, cell in enumerate(cells):
            r = items[cell]
            mean = -r["mean_CE_difference"]
            interval = r["CE_simultaneous_interval"]
            if interval is not None:
                low, high = -interval[1], -interval[0]
                color = "#006B59" if low > 0 else "#A85519" if high >= 0 else "#B42318"
                ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt="o", color=color,
                            capsize=3, lw=1.5, markersize=5)
            else:
                ax.plot(mean, y, "o", color="#7B8794")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Reference CE − candidate CE (nats)", fontsize=9)
        ax.set_yticks(range(len(cells)), [label(c) for c in cells])
        ax.tick_params(labelsize=9)
        ax.grid(axis="x", alpha=.15)
        for key in ("top", "right", "left"): ax.spines[key].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("New independent 80-world prediction comparison", fontsize=15, y=.98)
    fig.text(.02, .02,
        "Positive values favor the candidate. Bars are approximate simultaneous 95% intervals from the complete 32-coordinate\n"
        "cross-entropy and assigned-cost family, using 20,000 paired whole-world bootstrap resamples. All eight conditions are shown.",
        fontsize=8.5, va="bottom")
    fig.subplots_adjust(left=.27, right=.98, top=.86, bottom=.18, wspace=.18)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"joint_ppssl_ce_intervals.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certified", type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    if args.certified: certified(args.certified, args.output)
    if args.joint: joint(args.joint, args.output)


if __name__ == "__main__":
    main()
