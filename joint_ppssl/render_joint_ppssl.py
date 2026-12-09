"""Render every declared CE contrast from the saved simultaneous analysis."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run_joint_ppssl as run


def main():
    report = json.loads((run.ROOT / "reports" / "summary.json").read_text())
    records = report["primary_contrasts"]
    cells = sorted({r["cell_id"] for r in records})
    labels = []
    for cell in cells:
        sigma, task, budget = cell.split("_")
        labels.append(f"SD {sigma[1:].replace('p', '.')} · {task.capitalize()} · {100*float(budget[1:].replace('p','.')):g}%")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(8.4, 5.1))
    for role, color, offset, label in [("empirical_gold", "#31688e", -.13, "Efficient gold"),
                                        ("joint_PPSSL", "#c65d26", .13, "Jointly selected PP-SSL")]:
        local = [next(r for r in records if r["cell_id"] == cell and r["reference"] == role) for cell in cells]
        point = np.array([-r["mean_CE_difference"] for r in local])
        inferential = np.array([r["CE_simultaneous_interval"] is not None for r in local])
        lower = np.array([-r["CE_simultaneous_interval"][1] if r["CE_simultaneous_interval"] is not None else point[k] for k, r in enumerate(local)])
        upper = np.array([-r["CE_simultaneous_interval"][0] if r["CE_simultaneous_interval"] is not None else point[k] for k, r in enumerate(local)])
        axis.errorbar(point[inferential], (np.arange(len(cells)) + offset)[inferential],
                      xerr=np.vstack([point - lower, upper - point])[:, inferential], fmt="o", markersize=4.5,
                      capsize=3, color=color, linewidth=1.3, label=label)
        if (~inferential).any():
            axis.scatter(point[~inferential], (np.arange(len(cells)) + offset)[~inferential], marker="x", color=color)
    axis.axvline(0, color="#555555", linewidth=.8)
    axis.set_yticks(np.arange(len(cells)), labels)
    axis.invert_yaxis()
    axis.set_xlabel("Reference − candidate cross-entropy (nats); positive favors the candidate")
    axis.grid(axis="x", color="#dddddd", linewidth=.6)
    axis.set_title("New independent worlds: complete paired prediction comparisons", loc="left", pad=16, fontsize=12)
    axis.legend(loc="lower right", frameon=False, fontsize=9)
    figure.text(.01, .012, "80 paired worlds; bars are approximate simultaneous 95% intervals from the full 32-coordinate loss/resource family.", fontsize=8)
    figure.tight_layout(rect=[0, .035, 1, 1])
    out = run.ROOT / "reports"
    figure.savefig(out / "joint_ppssl_confirmation.pdf", bbox_inches="tight")
    figure.savefig(out / "joint_ppssl_confirmation.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
