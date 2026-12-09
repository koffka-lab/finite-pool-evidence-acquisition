"""Preserve every saved timing field and total unique completed method work.

This is a packaging operation after execution. It does not fit, select or
rescore any predictor, and keeps interrupted/resumed wall records distinct.
"""
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import run_joint_ppssl as run


def clock_fields(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("summaries", "power_history"):
                continue
            path = prefix + "/" + key
            if isinstance(child, (int, float)) and any(token in key for token in ("seconds", "_cpu", "_wall", "_elapsed")):
                result[path] = child
            elif isinstance(child, (dict, list)):
                result.update(clock_fields(child, path))
    elif isinstance(value, list) and value and isinstance(value[0], (dict, list)):
        for i, child in enumerate(value):
            result.update(clock_fields(child, prefix + "/" + str(i)))
    return result


def main():
    compact = run.ROOT / "compact"
    compact.mkdir(parents=True, exist_ok=True)
    totals = {}
    for phase in ("development", "confirmation"):
        root = run.SCRATCH / phase
        acquisition = continuation = evaluation = 0.
        banks = trajectories = 0
        target = compact / f"{phase}_additional_clocks.jsonl.xz"
        with lzma.open(target, "wt", preset=6) as stream:
            for kind in ("banks", "trajectories"):
                for path in sorted((root / kind).glob("*.json.gz")):
                    record = run.read_gzip(path)
                    clocks = clock_fields(record)
                    stream.write(run.encode({"file": kind + "/" + path.name,
                        "raw_file_sha256": run.sha(path), "timing_fields": clocks}).decode() + "\n")
                    if kind == "banks":
                        acquisition += record["prefix"]["process_seconds"]
                        banks += 1
                    else:
                        last = max(record["summaries"], key=lambda row: row["rounds"])
                        continuation += last["new_replay_process_seconds"]
                        evaluation += record["evaluation_cpu_seconds"]
                        trajectories += 1
        totals[phase] = {"unique_banks": banks, "unique_completed_trajectories": trajectories,
            "unique_bank_acquisition_CPU_seconds": acquisition,
            "unique_completed_continuation_CPU_seconds": continuation,
            "completed_method_CPU_seconds": acquisition + continuation,
            "separate_recorded_evaluation_CPU_seconds": evaluation,
            "no_repeated_acquisition_prefix_across_mixtures": True,
            "scope": "Sum of the saved clocks for every unique complete bank and every trajectory at its final checkpoint. Artifact serialization, world construction and interrupted work that never produced a complete record are not included."}
    manifest = json.loads((run.ROOT / "development" / "manifest.json").read_text())
    totals["development_execution_segments"] = {
        "resumed_driver_wall_seconds": manifest["driver_wall_seconds_this_invocation"],
        "resumed_world_receipts": manifest["world_receipts"],
        "prior_completed_world_receipts": json.loads((run.ROOT / "interruption_20261208" / "original_completed_world_receipts.json").read_text()),
        "resume_record": json.loads((run.ROOT / "interruption_20261208" / "RESUME_RECORD.json").read_text()),
        "first_interrupted_driver_total_wall_seconds": None,
        "first_driver_wall_scope": "The first invocation did not finish and wrote no complete driver-wall total. Its completed-context wall/CPU receipts are preserved. The final resumed-driver duration is not presented as the duration of the whole development study."}
    totals["confirmation_driver_wall_seconds"] = json.loads((run.ROOT / "confirmation" / "manifest.json").read_text())["driver_wall_seconds_this_invocation"]
    totals["clock_scope_note"] = "The legacy evaluation_cpu_seconds fields include post-training evaluation, row construction and model-NPZ serialization. Their totals are post-training evaluation/serialization CPU; original measured values are unchanged."
    run.write_json(run.ROOT / "COMPLETE_RESOURCE_TOTALS.json", totals)
    print(json.dumps({phase: totals[phase] for phase in ("development", "confirmation")}, indent=2))


if __name__ == "__main__": main()
