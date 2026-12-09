"""Portable analysis wrapper for either plain or losslessly packed metrics.

It reconstructs original authenticated metric files in a temporary directory
and invokes the unchanged, prospectively locked analysis script.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from metrics_codec import restore
from archive_codec import restore as restore_archive

ROOT = Path(__file__).resolve().parent


def materialize(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ["development_config.json", "confirmation_config.json", "CONFIRMATION_APPROVED.json", "preflight.json", "ANALYSIS_LOCK.json"]:
        shutil.copy2(ROOT / name, destination / name)
    for phase in ["development", "confirmation"]:
        (destination / phase).mkdir(parents=True, exist_ok=True)
        for name in ["manifest.json"] + (["selection.json"] if phase == "development" else []):
            shutil.copy2(ROOT / phase / name, destination / phase / name)
        plain = ROOT / phase / "all_rows.json.gz"
        codec = ROOT / "compact" / (phase + "_metrics.columns.xz")
        if plain.exists():
            shutil.copy2(plain, destination / phase / plain.name)
        else:
            data, _ = restore(codec)
            (destination / phase / plain.name).write_bytes(data)


def materialize_compact(destination):
    target = Path(destination) / "compact"
    shutil.copytree(ROOT / "compact", target)
    for name in ["development_bank_receipts", "confirmation_bank_receipts", "confirmation_models"]:
        suffix = ".npz" if name.endswith("models") else ".jsonl.xz"
        plain = target / (name + suffix)
        if not plain.exists():
            restore_archive(target / (name + ".archive.xz"), plain)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", action="store_true", help="Also verify all saved coefficients and paid receipts without refitting")
    parser.add_argument("--render", action="store_true", help="Render the complete comparison figure from regenerated intervals")
    parser.add_argument("--materialize-only", action="store_true", help="Restore authenticated records to --output for a separately requested refit")
    parser.add_argument("--temporary-root", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.materialize_only:
        materialize(args.output)
        return
    base = str(args.temporary_root) if args.temporary_root else "/dev/shm" if Path("/dev/shm").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="joint_ppssl_saved_", dir=base) as temporary:
        state = Path(temporary)
        materialize(state)
        common = ["--input-root", str(ROOT), "--source-root", str(ROOT / "source"), "--output-root", str(state)]
        # The frozen runner's import-time location parser allows argparse
        # abbreviations. Put its full --output-root after --output so the
        # explicit input-state root wins without editing frozen source.
        subprocess.run([sys.executable, str(ROOT / "analyze_joint_ppssl.py"),
                        "--output", str(args.output.resolve()), *common], check=True)
        if args.render:
            (state / "reports").mkdir(exist_ok=True)
            shutil.copy2(args.output / "summary.json", state / "reports" / "summary.json")
            subprocess.run([sys.executable, str(ROOT / "render_joint_ppssl.py"), *common], check=True)
            for extension in ["pdf", "png"]:
                shutil.copy2(state / "reports" / ("joint_ppssl_confirmation." + extension), args.output)
        if args.audit:
            materialize_compact(state)
            subprocess.run([sys.executable, str(ROOT / "package_and_audit.py"), *common], check=True)
            shutil.copy2(state / "SAVED_OUTPUT_AUDIT.json", args.output / "SAVED_OUTPUT_AUDIT.json")


if __name__ == "__main__": main()
