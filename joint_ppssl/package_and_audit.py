"""Compact new-study records and audit saved outputs without fitting.

Use --package once while raw records exist; subsequent invocations audit the
compact bundle and regenerate only public synthetic worlds for scoring.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import time
import numpy as np
import run_joint_ppssl as run
from federated_learning import evaluate
from incident_world import COARSE


def read_receipts(path):
    with lzma.open(path, "rt") as stream:
        for line in stream:
            entry = json.loads(line)
            yield entry["file"], entry["record"]


def bank_receipt(record, raw_hash):
    acq = record["acquisition"]
    # Preserve irreproducible clocks and every actually issued paid outcome.
    # Full planner workspaces are deterministic and can be rebuilt from source.
    return {
        "raw_bank_sha256": raw_hash,
        **{key: record[key] for key in ["configuration_sha256", "recipe", "world_feature_sha256",
                                      "resources", "prefix", "ledger", "audit_commits", "original_client_weights", "summaries"]},
        "acquisition_record_keys": sorted(acq),
        "acquisition_timing_and_decisions": {key: value for key, value in acq.items()
            if key in ["allocation", "audits", "optional_audit_gate", "policy", "budget",
                       "controller_and_acquisition_cpu_seconds", "controller_and_acquisition_wall_seconds",
                       "serialized_planner_bytes", "extra_logical_communication_bytes"]},
        "reconstruction": "Regenerate scientific bank with frozen recipe/seed/source; preserve measured clocks, logical bytes and actually issued outcomes from this receipt. Regenerated clocks are new measurements, not original observations.",
    }


def package():
    compact = run.ROOT / "compact"
    compact.mkdir(parents=True, exist_ok=True)
    for phase in ["development", "confirmation"]:
        cfg = run.load_config(phase)
        index = run.read_gzip(run.ROOT / phase / "raw_record_index.json.gz")
        raw = run.SCRATCH / phase
        count = 0
        receipt_path = compact / f"{phase}_bank_receipts.jsonl.xz"
        temporary_receipts = receipt_path.with_name(receipt_path.name + ".tmp")
        with lzma.open(temporary_receipts, "wt", preset=6) as stream:
            for relative, digest in index.items():
                if not relative.startswith("banks/"):
                    continue
                path = raw / relative
                if run.sha(path) != digest:
                    raise ValueError("Raw bank changed")
                record = run.read_gzip(path)
                if record["configuration_sha256"] != cfg["_sha"]:
                    raise ValueError("Raw bank configuration mismatch")
                stream.write(run.encode({"file": path.name, "record": bank_receipt(record, digest)}).decode() + "\n")
                count += 1
        os.replace(temporary_receipts, receipt_path)
        if count != cfg["expected_banks"]:
            raise ValueError("Incomplete compact bank receipts")
        if phase == "confirmation":
            models, endpoints = {}, {}
            rows = run.read_gzip(run.ROOT / phase / "all_rows.json.gz")
            for row in rows:
                ident = row["trajectory_id"]
                if ident in models:
                    raise ValueError("Confirmation must have one checkpoint per trajectory")
                path = raw / "trajectories" / (ident + ".npz")
                record_path = raw / "trajectories" / (ident + ".json.gz")
                record = run.read_gzip(record_path)
                if run.sha(path) != record["models_sha256"] or run.sha(path) != index[str(path.relative_to(raw))]:
                    raise ValueError("Raw endpoint changed")
                with np.load(path, allow_pickle=False) as saved:
                    models[ident] = saved[f"W_{row['rounds']}"]
                endpoints[ident] = {"bank_file": record["bank_file"], "bank_sha256": record["bank_sha256"],
                    "raw_models_sha256": record["models_sha256"], "operator": record["operator"],
                    "evaluation_cpu_seconds": record["evaluation_cpu_seconds"],
                    "power_history": record["power_history"]}
            temp = compact / "confirmation_models.npz.tmp"
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **models)
            os.replace(temp, compact / "confirmation_models.npz")
            run.write_gzip(compact / "confirmation_endpoint_records.json.gz", endpoints)
    paths = sorted(p for p in compact.iterdir() if p.is_file() and p.name != "manifest.json")
    run.write_json(compact / "manifest.json", {"complete": True,
        "files": {p.name: {"sha256": run.sha(p), "bytes": p.stat().st_size} for p in paths},
        "stored_confirmation_models": 2560, "stored_bank_receipts": 3072,
        "development_model_reconstruction": "The complete development scores, settings, seeds and receipt clocks are retained. All development coefficients and deterministic planner workspaces can be refitted from the frozen byte-preserved simulator; new fitting clocks are separately reported.",
        "original_results_unchanged": True})


def audit():
    started = time.perf_counter()
    cfg = run.load_config("confirmation")
    development_cfg = run.load_config("development")
    compact = run.ROOT / "compact"
    manifest = json.loads((compact / "manifest.json").read_text())
    for name, record in manifest["files"].items():
        if run.sha(compact / name) != record["sha256"]:
            raise ValueError("Compact record changed: " + name)
    approval = json.loads((run.ROOT / "CONFIRMATION_APPROVED.json").read_text())
    if approval["confirmation_configuration_sha256"] != cfg["_sha"]:
        raise ValueError("Approval does not bind the executed confirmation")
    old = json.loads((run.INPUT_ROOT / "original_confirmation_configuration.json").read_text())
    for original in old["recipes"]:
        if original["selected_role"] not in ("candidate", "empirical_gold"):
            continue
        new = next(r for r in cfg["recipes"] if r["recipe_id"] == original["recipe_id"])
        for key, value in original.items():
            if key == "multipliers" and original["candidate"]:
                assert new[key] == value + [0.]
            else:
                assert new[key] == value
    development = run.read_gzip(run.ROOT / "development" / "all_rows.json.gz")
    if len(development) != 63360:
        raise ValueError("Incomplete development outcome archive")
    groups = {}
    for row in development:
        key = (row["cell_id"], row["setting_id"], row["rounds"])
        groups.setdefault(key, []).append(row)
    assert len(groups) == 7920
    best = {}
    for key, values in groups.items():
        assert sorted(v["seed"] for v in values) == list(range(7101, 7109))
        criterion = (math.fsum(v["cross_entropy"] for v in values) / 8,
                     math.fsum(v["complete_process_seconds"] for v in values) / 8,
                     key[2], key[1])
        if key[0] not in best or criterion < best[key[0]][0]:
            best[key[0]] = criterion, key
    selected = json.loads((run.ROOT / "development" / "selection.json").read_text())["joint_selection"]
    for choice in selected:
        assert best[choice["cell_id"]][1] == (choice["cell_id"], choice["setting_id"], choice["rounds"])
    ledger_checks = 0
    for phase, phase_cfg in [("development", development_cfg), ("confirmation", cfg)]:
        phase_count = 0
        for _, receipt in read_receipts(compact / f"{phase}_bank_receipts.jsonl.xz"):
            assert receipt["configuration_sha256"] == phase_cfg["_sha"]
            total = math.fsum(float(event.get("price", 0.)) for event in receipt["ledger"])
            assert abs(total - receipt["resources"]["total_cost"]) < 1e-7
            assert receipt["original_client_weights"] == [1 / 8] * 8
            assert receipt["prefix"]["process_seconds"] >= 0 and receipt["prefix"]["elapsed_seconds"] >= 0
            ledger_checks += 1
            phase_count += 1
        assert phase_count == phase_cfg["expected_banks"]
    receipts = {name: {key: record[key] for key in ["raw_bank_sha256", "world_feature_sha256", "resources"]}
                for name, record in read_receipts(compact / "confirmation_bank_receipts.jsonl.xz")}
    endpoints = run.read_gzip(compact / "confirmation_endpoint_records.json.gz")
    rows = run.read_gzip(run.ROOT / "confirmation" / "all_rows.json.gz")
    assert len(rows) == len(endpoints) == 2560
    rows_by_world = {}
    for row in rows:
        rows_by_world.setdefault((row["seed"], row["feature_sigma"]), []).append(row)
    assert len(rows_by_world) == 160
    maxima = {name: 0. for name in ["cross_entropy", "accuracy", "macro_recall", "macro_f1", "brier", "ece_10_bins"]}
    with np.load(compact / "confirmation_models.npz", allow_pickle=False) as models:
        assert len(models.files) == 2560
        for (seed, sigma), local_rows in sorted(rows_by_world.items()):
            ctx = run.context(seed, sigma, cfg)
            paired = {}
            for row in local_rows:
                record = endpoints[row["trajectory_id"]]
                receipt = receipts[record["bank_file"]]
                assert record["bank_sha256"] == receipt["raw_bank_sha256"]
                assert receipt["world_feature_sha256"] == ctx["feature_sha"]
                assert receipt["resources"]["total_cost"] == row["expenditure"]
                assert receipt["resources"]["new_gold_labels"] == row["paid_gold"]
                assert abs(row["primary_J"] - (row["expenditure"] + 10 * row["complete_process_seconds"]
                                               + 1e-6 * row["complete_logical_bytes"])) < 1e-8
                assert row["expenditure"] <= row["budget_fraction"] * ctx["whole_gold"] + 1e-7
                C = np.eye(12) if row["ontology"] == "fine" else COARSE
                score = evaluate(models[row["trajectory_id"]], ctx["TX"], ctx["testlabels"], C, ctx["p"])
                for metric in maxima:
                    error = abs(score[metric] - row[metric])
                    maxima[metric] = max(maxima[metric], error)
                    assert error < 1e-12
                paired[row["cell_id"], row["selected_role"]] = record["bank_sha256"]
            for cell, role in paired:
                if role == "candidate":
                    assert paired[cell, role] == paired[cell, "candidate_zero_mixture"]
    report = {"pass": True, "source_and_configuration_hashes_verified": True,
        "original_candidate_and_gold_recipes_unchanged": True,
        "joint_selection_independently_recomputed_from_all_63360_scores": True,
        "complete_joint_recipes": 7920, "ledger_receipts_checked": ledger_checks,
        "confirmation_saved_models_independently_rescored": 2560,
        "worlds": 80, "paired_feature_conditions": 2, "score_max_absolute_discrepancies": maxima,
        "same_bank_mixture_comparisons_verified": 640,
        "all_original_client_weights_and_hard_caps_verified": True,
        "no_acquisition_or_model_fitting_during_audit": True,
        "confirmation_configuration_sha256": cfg["_sha"],
        "analyzer_sha256": run.sha(run.BUNDLE_ROOT / "analyze_joint_ppssl.py"),
        "audit_source_sha256": run.sha(__file__), "elapsed_seconds": time.perf_counter() - started}
    run.write_json(run.ROOT / "SAVED_OUTPUT_AUDIT.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[run._location_parser])
    parser.add_argument("--package", action="store_true")
    arguments = parser.parse_args()
    if arguments.package:
        package()
    audit()
