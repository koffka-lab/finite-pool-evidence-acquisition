"""Single portable entry point for saved-result analyses; never fits a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run(arguments):
    env = dict(os.environ)
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[variable] = "1"
    subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT,
                   env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for reconstructed analyses and TeX displays")
    parser.add_argument("--only", nargs="+", choices=("original", "certified", "joint", "directions"),
                        default=("original", "certified", "joint", "directions"))
    args = parser.parse_args()
    out = args.output.resolve()
    if out == ROOT or ROOT in out.parents and out.parts[len(ROOT.parts)] not in ("verification", "replay"):
        raise ValueError("Choose a separate output directory, or a directory under verification/ or replay/.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new empty output directory; frozen results are never overwritten.")
    out.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "PACKAGE_INPUT_HASHES.json"
    if manifest.exists():
        for name, digest in json.loads(manifest.read_text()).items():
            path = ROOT / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Review-package input changed: {name}")
    completed = []
    if "original" in args.only:
        run([ROOT / "saved_diagnostics/analyze_saved_diagnostics.py", "--archive",
             ROOT / "inputs/Original_OpenRCA2_Table_Inputs.zip", "--output", out / "original"])
        run([ROOT / "build_saved_tables.py", "--inputs", ROOT / "inputs",
             "--diagnostics", out / "original", "--output", out / "tables"])
        completed.append("original")
    if "certified" in args.only:
        run([ROOT / "certified/run_certified_study.py", "--root", ROOT / "certified",
             "--mode", "analyze", "--input", ROOT / "certified/confirmation_metrics",
             "--output", out / "certified"])
        run([ROOT / "certified/render_certified_report.py", "--input", out / "certified",
             "--output", out / "certified"])
        run([ROOT / "build_supporting_tables.py", "--finite-input",
             ROOT / "certified/finite_policy_comparison.json", "--certified-resources",
             out / "certified/certified_resources.csv", "--certified-epochs", out / "certified",
             "--output", out / "tables"])
        completed.append("certified")
    if "joint" in args.only:
        run([ROOT / "joint_ppssl/reproduce_saved.py", "--output", out / "joint_ppssl"])
        run([ROOT / "build_supporting_tables.py", "--joint-tables",
             out / "joint_ppssl/revision_joint_ppssl_results.tex", "--output", out / "tables"])
        completed.append("joint")
    if "directions" in args.only:
        if (ROOT / "direction_controls/analyze_saved_controls.py").exists():
            direction_root = ROOT / "direction_controls"
            temporary = None
        else:
            temporary = tempfile.TemporaryDirectory(prefix="revision_directions_")
            direction_root = Path(temporary.name)
            run([ROOT / "support/scientific_archive_codec.py", "restore", "--archive",
                 ROOT / "data/Direction_Controls_Complete.lossless", "--output", direction_root,
                 "--report", out / "DIRECTION_RESTORATION.json"])
        try:
            run([direction_root / "analyze_saved_controls.py", "--package", direction_root,
                 "--original-inputs", ROOT / "inputs/Original_OpenRCA2_Table_Inputs.zip",
                 "--output", out / "direction_controls"])
            run([direction_root / "render_controls.py", "--input", out / "direction_controls",
                 "--output", out / "direction_manuscript"])
        finally:
            if temporary is not None:
                temporary.cleanup()
        run([ROOT / "build_supporting_tables.py", "--direction-input",
             out / "direction_controls/DIRECTION_PRIMARY_TABLE.csv", "--output", out / "tables"])
        completed.append("directions")
    if "certified" in completed and "joint" in completed:
        run([ROOT / "build_revision_figures.py", "--certified", out / "certified/summary.json",
             "--joint", out / "joint_ppssl/summary.json", "--output", out / "figures"])
    receipt = {"completed": completed, "models_refitted": False,
               "new_labels_or_worlds_acquired": False,
               "older_synthetic_RE1_scope": "Original authenticated summary records; no refit or independent replication claimed.",
               "recorded_prediction_scope": "Scores recomputed from saved final predictions, labels, groups and weights.",
               "outputs": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(out.rglob("*")) if p.is_file()}}
    (out / "REPLAY_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"completed": completed, "output": str(out), "files": len(receipt["outputs"])}, indent=2))


if __name__ == "__main__":
    main()
