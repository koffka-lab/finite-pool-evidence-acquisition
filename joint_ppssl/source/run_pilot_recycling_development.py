"""Authenticated zero-acquisition common-engine replay on exposed worlds only."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from feature_overlap_world import FeatureOverlapWorld
from incident_world import COARSE
from federated_learning import FederatedFeatures, feature_digest, evaluate
from pilot_recycling_replay import (build_recycled_operator, build_reference_operator,
                                    build_online_reference, train_common, OnlineOperator)

ROOT = Path(__file__).resolve().parent
SOURCES = [
    "pilot_recycling_replay.py", "run_pilot_recycling_development.py",
    "build_pilot_recycling_development.py", "PILOT_RECYCLING_DEVELOPMENT_PROTOCOL.md",
    "feature_overlap_world.py", "incident_world.py", "federated_learning.py",
    "paired_control_variates.py", "paired_gradient_replay.py", "ppssl_safe_step_replay.py",
    "charged_multifidelity.py", "pilot_residual_controller.py", "family_unknown_controller.py",
    "family_quotient_controller.py", "committed_calibration_controller.py",
    "family_unknown_evidence.py", "stochastic_evidence.py", "stochastic_calibration.py",
    "stochastic_moments.py", "task_quotient_information.py",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes():
    return {name: sha(ROOT / name) for name in SOURCES}


def plain(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, dict): return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)): return [plain(x) for x in v]
    return v


def atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data); os.replace(tmp, path)


def inherited_prefix(paid, kind):
    """Preserve historical acquisition; replace only obsolete final setup/fit."""
    if kind == "recycled_control":
        row = next(r for r in paid["summaries"] if r["mode"] == "pilot_fixed_local")
    else:
        row = paid["summaries"][0]
    if "complete_process_seconds" in row:
        pc = row["complete_process_seconds"] - row["training_cpu_seconds"] - row["bank_setup_cpu_seconds"]
        pw = row["complete_elapsed_seconds"] - row["training_wall_seconds"] - row["bank_setup_wall_seconds"]
        by = row["query_serialized_bytes"] + row["planning_serialized_bytes"] + row["auxiliary_fit_logical_bytes"]
        scope = "Historical continuous pre-setup acquisition/planning prefix, excluding both obsolete final setup and final training"
    else:
        pc, pw = row["acquisition_cpu_seconds"], row["acquisition_wall_seconds"]
        info = paid["training"][str(row["rounds"])]
        by = row["logical_communication_bytes"] - row["curvature_setup_bytes"] - info["logical_training_bytes"]
        scope = "Historical measured acquisition/planning stage; its original measurement scope is retained, not relabeled a continuous outer clock"
    if (pc + 1e-8 < row["acquisition_cpu_seconds"] or pw + 1e-8 < row["acquisition_wall_seconds"]
            or by < paid["resources"]["serialized_bytes"]):
        raise ValueError("Historical acquisition was undercharged")
    return {"process_seconds": float(pc), "elapsed_seconds": float(pw), "logical_bytes": int(by),
            "scope": scope, "row": row}


def completed_record(target, array_path, config, job):
    if not target.exists() or not array_path.exists(): return None
    record = json.loads(gzip.decompress(target.read_bytes()))
    if record["configuration_sha256"] != config["_sha256"] or record["job"] != job:
        raise ValueError("Completed replay lock or job changed")
    jp = target.parent / "attempts" / f"{record['invocation']}_{job['job_id']}.json"
    if not jp.exists(): return None
    j = json.loads(jp.read_text())
    if j.get("status") != "artifacts_completed": return None
    if (j["configuration_sha256"] != config["_sha256"] or j["record_sha256"] != sha(target)
            or j["array_sha256"] != record["array_sha256"] or sha(array_path) != record["array_sha256"]):
        raise ValueError("Completed replay record/array authentication failed")
    with np.load(array_path) as z:
        if not all(f"W_{t}" in z and np.isfinite(z[f"W_{t}"]).all() for t in config["round_grid"]):
            raise ValueError("Incomplete replay arrays")
    return record


def authenticate_parent(entry):
    for pathkey, hashkey in (("record_path", "record_sha256"), ("array_path", "array_sha256"),
                             ("early_record_path", "early_record_sha256"), ("early_array_path", "early_array_sha256")):
        if pathkey in entry and sha(ROOT / entry[pathkey]) != entry[hashkey]:
            raise ValueError("An immutable parent bank or recovery record changed")
    paid = json.loads(gzip.decompress((ROOT / entry["record_path"]).read_bytes()))
    if paid["configuration_sha256"] != entry["parent_configuration_sha256"]:
        raise ValueError("Parent bank configuration differs from frozen provenance")
    return paid


def recovery_check(models, records, paid, entry, job, config):
    if job["kind"] == "recycled_control" and job["multiplier"] != 0:
        return {"required": False, "reason": "Declared new deterministic pilot mixture"}
    prefix = ("W_pilot_fixed_local_" if job["kind"] == "recycled_control" else
              "W_standard_online_" if entry["parent_study"] == "kais_paired_control_development_01" else "W_")
    old_models, old_power = {}, {}
    with np.load(ROOT / entry["array_path"]) as z:
        for t in config["round_grid"]:
            if prefix + str(t) in z: old_models[t] = z[prefix + str(t)]
    if "early_array_path" in entry:
        with np.load(ROOT / entry["early_array_path"]) as z:
            for t in config["round_grid"]:
                if "W_" + str(t) in z: old_models[t] = z["W_" + str(t)]
    if sorted(old_models) != sorted(config["round_grid"]):
        raise ValueError("All declared checkpoints require authenticated parent recovery arrays")
    if job["kind"] == "standard_PPSSL":
        training = paid["training"].get("standard_online", paid["training"])
        old_power.update({int(t): r["online_lambda"] for t, r in training.items()})
        if "early_record_path" in entry:
            early = json.loads(gzip.decompress((ROOT / entry["early_record_path"]).read_bytes()))
            old_power.update({int(t): r["online_lambda"] for t, r in early["training"].items()})
    rows = []
    for t in config["round_grid"]:
        difference = float(np.max(np.abs(models[t] - old_models[t])))
        pdiff = abs(records[t]["online_lambda"] - old_power[t]) if old_power else 0.
        if difference > config["recovery"]["absolute_model_tolerance"] or pdiff > config["recovery"]["absolute_power_tolerance"]:
            raise ArithmeticError(f"Common-engine recovery tolerance exceeded: {job['job_id']}, {t}, {difference}, {pdiff}")
        rows.append({"rounds": t, "model_max_absolute_error": difference,
                     "model_bitwise_equal": bool(np.array_equal(models[t], old_models[t])),
                     "online_power_absolute_error": float(pdiff) if old_power else None})
    return {"required": True, "passed": True, "checkpoints": rows,
            "model_max_absolute_error": max(r["model_max_absolute_error"] for r in rows),
            "all_models_bitwise_equal": all(r["model_bitwise_equal"] for r in rows),
            "scope": "Same mathematical bank and update; new batched residual implementation, explicitly checked floating-point regrouping"}


def run_job(context, entry, paid, job, config, out, invocation):
    key = job["job_id"]; target, array_path = out / (key + ".json.gz"), out / (key + ".npz")
    old = completed_record(target, array_path, config, job)
    if old is not None: return old["summaries"], old["physical_replay"], False
    if shutil.disk_usage(out).free < config["minimum_free_bytes"]:
        raise OSError("Storage headroom below frozen600MB floor; resume the same lock")
    for path in (target, array_path):
        if path.exists():
            orphan = out / "incomplete_attempts"; orphan.mkdir(exist_ok=True)
            os.replace(path, orphan / (invocation + "_" + path.name))
    attempt = {"invocation": invocation, "job_id": key, "configuration_sha256": config["_sha256"], "status": "started"}
    jp = out / "attempts" / f"{invocation}_{key}.json"; atomic(jp, json.dumps(attempt).encode())
    if paid["world_feature_sha256"] != context["feature_sha"]:
        raise ValueError("Original public feature pool changed")
    C = np.eye(12) if entry["ontology"] == "fine" else COARSE
    # Parent authentication is an archival check. This continuous prospective
    # clock begins before paid-bank role validation/reconstruction and fitting.
    rc, rw = time.process_time(), time.perf_counter()
    inherited = inherited_prefix(paid, job["kind"])
    sc, sw = time.process_time(), time.perf_counter()
    if job["kind"] == "recycled_control":
        op = build_recycled_operator(context["public"], paid,
            multiplier=job["multiplier"], candidate_cap=entry["budget_fraction"])
    elif job["kind"] == "standard_PPSSL":
        op = build_online_reference(context["public"], paid, C)
    else:
        op = build_reference_operator(context["public"], paid)
    setup_cpu, setup_wall = time.process_time() - sc, time.perf_counter() - sw
    models, timing, history = train_common(op, config["round_grid"], inherited=inherited,
        replay_cpu_start=rc, replay_wall_start=rw)
    physical = {"setup_process_seconds": setup_cpu, "setup_elapsed_seconds": setup_wall,
                "training_process_seconds": timing[max(config["round_grid"])]["training_cpu_seconds"],
                "training_elapsed_seconds": timing[max(config["round_grid"])]["training_wall_seconds"],
                "policy_work_process_seconds": time.process_time() - rc,
                "policy_work_elapsed_seconds": time.perf_counter() - rw,
                "new_acquisitions": 0, "new_tariff": 0.}
    attempt.update(status="policy_completed", physical_replay=physical); atomic(jp, json.dumps(attempt).encode())
    ec, ew = time.process_time(), time.perf_counter()
    recovery = recovery_check(models, timing, paid, entry, job, config)
    # Clean labels are evaluator-only, and first accessed after every update.
    labels, testlabels = context["world"].evaluator_labels("train"), context["world"].evaluator_labels("test")
    original = inherited["row"]; summaries, evaluations = [], {}
    for t in config["round_grid"]:
        ev = evaluate(models[t], context["TX"], testlabels, C, context["p"])
        tev = evaluate(models[t], context["X"], labels, C, context["p"])
        row = {"seed": entry["seed"], "feature_sigma": entry["feature_sigma"], "ontology": entry["ontology"],
               "reference_budget_fraction": entry["reference_budget_fraction"], "budget_fraction": entry["budget_fraction"],
               "name": job["name"], "parent_name": entry["name"], "selection_family": job["selection_family"],
               "setting_id": job["setting_id"], "job_id": key, "parent_bank_id": entry["bank_id"],
               "mode": job["kind"], "multiplier": job.get("multiplier"), "rounds": t,
               "expenditure": original["expenditure"], "gold_cost": original["gold_cost"], "tool_cost": original["tool_cost"],
               "new_gold_labels": original["new_gold_labels"], "fresh_tool_calls": original["fresh_tool_calls"],
               "optional_audits": original.get("optional_audits"), "realized_budget_fraction": original["realized_budget_fraction"],
               "query_cpu_seconds": original["query_cpu_seconds"], "controller_cpu_seconds": original["controller_cpu_seconds"],
               "acquisition_cpu_seconds": original["acquisition_cpu_seconds"], "acquisition_wall_seconds": original["acquisition_wall_seconds"],
               "inherited_acquisition_process_seconds": inherited["process_seconds"],
               "inherited_acquisition_elapsed_seconds": inherited["elapsed_seconds"],
               "bank_setup_cpu_seconds": setup_cpu, "bank_setup_wall_seconds": setup_wall,
               **timing[t], "train_cross_entropy": tev["cross_entropy"],
               **{k: ev[k] for k in ("cross_entropy", "accuracy", "macro_recall", "macro_f1", "brier", "ece_10_bins")},
               "development_only": True, "replay_new_queries": 0, "replay_new_tariff": 0.,
               "timing_origin": "historical_full_acquisition_plus_new_common_engine_setup_and_training",
               "fixed_W_unconditional_recycling_theorem": job["kind"] == "recycled_control",
               "conditional_on_pilot_unbiased_recycling_claim": False,
               "adaptive_reuse_unbiased_update_claim": False}
        row["primary_scalar_expenditure"] = row["expenditure"] + 10 * row["complete_process_seconds"] + 1e-6 * row["complete_logical_bytes"]
        summaries.append(row)
        # Compact task metrics only; complete paid rows remain in parent files.
        evaluations[t] = {"test": ev, "train": tev}
    record = {"configuration_sha256": config["_sha256"], "job": job, "parent": entry,
              "world_feature_sha256": context["feature_sha"], "operator": op.record,
              "inherited_prefix": {k: v for k, v in inherited.items() if k != "row"},
              "training": timing, "summaries": summaries, "evaluations": evaluations,
              "recovery": recovery, "physical_replay": physical,
              "diagnostic_process_seconds": time.process_time() - ec,
              "diagnostic_elapsed_seconds": time.perf_counter() - ew,
              "new_acquisitions": 0, "new_tariff": 0., "invocation": invocation,
              "scope": "Exposed development only, no parent acquisition repeated, historical acquisition clocks retained with their stated scope"}
    arrays = {f"W_{t}": W for t, W in models.items()}
    if isinstance(op, OnlineOperator):
        arrays["online_power_history"] = np.asarray(history, float)
    else:
        arrays.update(moment=op.moment, sample_gram=op.sample_gram)
    tmp = array_path.with_name(array_path.name + ".tmp")
    with tmp.open("wb") as f: np.savez_compressed(f, **arrays)
    os.replace(tmp, array_path); record["array_sha256"] = sha(array_path)
    atomic(target, gzip.compress(json.dumps(plain(record), separators=(",", ":"), allow_nan=False).encode(), compresslevel=5, mtime=0))
    attempt.update(status="artifacts_completed", record_sha256=sha(target), array_sha256=record["array_sha256"])
    atomic(jp, json.dumps(attempt).encode())
    print(json.dumps({"done": key, "new_queries": 0, "replay_process_seconds": physical["policy_work_process_seconds"]}), flush=True)
    return summaries, physical, True


def run_world(seed, sigma, config, out_string, invocation):
    if seed not in range(7101, 7109) or sigma not in (.3, .5):
        raise ValueError("Only original exposed development worlds are allowed")
    world = FeatureOverlapWorld(seed, feature_sigma=sigma)
    X, TX = tuple(v.features for v in world.public_train), tuple(v.features for v in world.public_test)
    p = np.full(len(X), 1 / len(X)); public = FederatedFeatures(X, TX, p)
    context = {"seed": seed, "world": world, "X": X, "TX": TX, "p": p, "public": public,
               "feature_sha": feature_digest(public)}
    entries = [r for r in config["paid_banks"] if r["seed"] == seed and r["feature_sigma"] == sigma]
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(sigma * 100), 654203]))
    rows, physical, new = [], [], []
    out = Path(out_string)
    for index in rng.permutation(len(entries)):
        entry = entries[index]; paid = authenticate_parent(entry)
        jobs = [j for j in config["jobs"] if j["parent_bank_id"] == entry["bank_id"]]
        for j in rng.permutation(len(jobs)):
            group, work, created = run_job(context, entry, paid, jobs[j], config, out, invocation)
            rows.extend(group); physical.append(work)
            if created: new.append(work)
    return rows, physical, new


def work(payload): return run_world(*payload)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4); args = parser.parse_args()
    config = json.loads(args.config.read_text()); config["_sha256"] = sha(args.config)
    if (not config["frozen_development"] or config["seeds"] != list(range(7101, 7109))
            or config["source_sha256"] != hashes() or args.workers not in range(1, 5)
            or len(config["jobs"]) != 5152 or config["expected_checkpoint_rows"] != 56672):
        raise ValueError("Frozen replay scope/source lock changed")
    out = ROOT / "results" / config["study"]; out.mkdir(parents=True, exist_ok=True)
    for directory in ("attempts", "invocations", "source_snapshot"): (out / directory).mkdir(exist_ok=True)
    cp = out / "config.json"
    if cp.exists() and sha(cp) != config["_sha256"]: raise ValueError("Output configuration changed")
    if not cp.exists(): cp.write_bytes(args.config.read_bytes())
    for name, digest in hashes().items():
        dest = out / "source_snapshot" / name
        if dest.exists() and sha(dest) != digest: raise ValueError("Source snapshot changed")
        if not dest.exists(): dest.write_bytes((ROOT / name).read_bytes())
    invocation, started = str(time.time_ns()), time.perf_counter()
    inv = {"invocation": invocation, "configuration_sha256": config["_sha256"], "complete": False,
           "workers": args.workers, "shared_host": True,
           "thread_environment": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    ip = out / "invocations" / (invocation + ".json"); atomic(ip, json.dumps(inv).encode())
    payload = [(s, sigma, config, str(out), invocation) for s in config["seeds"] for sigma in config["feature_sigmas"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool: groups = list(pool.map(work, payload))
    rows = [r for group, _, _ in groups for r in group]
    physical = [r for _, group, _ in groups for r in group]
    new = [r for _, _, group in groups for r in group]
    if (len(physical) != config["expected_trajectories"] or len(rows) != config["expected_checkpoint_rows"]
            or len({(r["job_id"], r["rounds"]) for r in rows}) != len(rows)):
        raise ValueError("Incomplete or duplicated frozen replay")
    inv.update(complete=True, driver_wall_seconds=time.perf_counter() - started,
               newly_completed_trajectories=len(new), newly_completed_process_seconds=sum(r["policy_work_process_seconds"] for r in new))
    atomic(ip, json.dumps(inv, indent=2).encode())
    manifest = {"complete": True, "study": config["study"], "configuration_sha256": config["_sha256"],
                "source_sha256": hashes(), "trajectories": len(physical), "checkpoint_rows": len(rows),
                "new_acquisitions": 0, "new_tariff": 0., "seeds": config["seeds"],
                "physical_replay_process_seconds": sum(r["policy_work_process_seconds"] for r in physical),
                "physical_replay_elapsed_seconds": sum(r["policy_work_elapsed_seconds"] for r in physical),
                "last_invocation": inv, "invocation_files": sorted(p.name for p in (out / "invocations").glob("*.json")),
                "scope": "Only setup/training newly executed; every hypothetical recipe retains complete historical acquisition with its original clock scope",
                "report_destination": "Separate research record; unsuccessful development is not a manuscript appendix"}
    summary_data = json.dumps(plain(rows), separators=(",", ":")).encode()
    atomic(out / "summary_7101_7108.json.gz", gzip.compress(summary_data, compresslevel=5, mtime=0))
    manifest["summary_sha256"] = sha(out / "summary_7101_7108.json.gz")
    atomic(out / "manifest_7101_7108.json", json.dumps(manifest, indent=2).encode())
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__": main()
