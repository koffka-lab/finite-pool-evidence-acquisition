"""Joint PP-SSL development and separately locked synthetic confirmation.

The scientific acquisition and training functions are byte-preserved copies
of the historical implementation. This driver changes the selection grid,
new confirmation seeds, records, and the same-bank pilot-mixture ablation.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

BUNDLE_ROOT = Path(__file__).resolve().parent
_location_parser = argparse.ArgumentParser(add_help=False)
_location_parser.add_argument("--source-root", type=Path)
_location_parser.add_argument("--input-root", type=Path)
_location_parser.add_argument("--output-root", type=Path)
_location_parser.add_argument("--raw-root", type=Path)
_locations, _remaining_arguments = _location_parser.parse_known_args()
ROOT = (_locations.output_root or BUNDLE_ROOT).resolve()
INPUT_ROOT = (_locations.input_root or BUNDLE_ROOT).resolve()
SOURCE_ROOT = (_locations.source_root or BUNDLE_ROOT / "source").resolve()
sys.path.insert(0, str(SOURCE_ROOT))
import numpy as np
import pandas as pd
import scipy
import run_historical_recycling_20261208 as core
from feature_overlap_world import FeatureOverlapWorld
from federated_learning import FederatedFeatures, feature_digest, evaluate
from family_unknown_evidence import build_unknown_family_menu
from incident_world import COARSE
from historical_pilot_recycling_20261208 import (
    build_historical_recycled, build_blended_ppssl, train_blended_ppssl,
)
from pilot_recycling_replay import build_reference_operator
from pilot_recycling_stable_replay import train_common

SCRATCH = (_locations.raw_root or Path("/dev/shm/major_revision_cf9398_ppssl")).resolve()
ROUND_GRID = [1, 2, 5, 10, 20, 40, 75, 150, 300, 600, 1200]
MULTIPLIERS = [0., .5, 1., 1.5, 2.]
PPSSL_TUPLES = sorted([(s, p, q) for s in range(4) for p in (8, 16) for q in (1., 4.)]
                      + [(0, 4, 2.), (1, 4, 2.)])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(obj):
    return json.dumps(core.plain(obj), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def write_json(path, obj):
    atomic(path, encode(obj))


def read_gzip(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def write_gzip(path, obj):
    atomic(path, gzip.compress(encode(obj), compresslevel=6, mtime=0))


def source_hashes():
    return {"run_joint_ppssl.py": sha(Path(__file__)),
            **{"source/" + p.name: sha(p) for p in sorted(SOURCE_ROOT.glob("*.py"))}}


def base_config():
    return {
        "feature_sigmas": [.3, .5], "ontologies": ["coarse", "fine"],
        "reference_caps": [.05, .10], "candidate_caps": [.049, .099],
        "family_rates": [.10, .55, .65],
        "fine_profiles": [[.10, .08, .03], [.55, .20, .08], [.65, .20, .08]],
        "delta_Q": .01, "delta_M": .05,
        "common_controller": {"pilot_rounds": 150, "audit_fraction": .2, "audit_cap": 64},
        "primary_prices": {"process_seconds": 10., "logical_bytes": 1e-6},
        "price_grid": {"process_seconds": [0., 1., 10., 100., 1000.], "logical_bytes": [0., 1e-6, 1e-4]},
        "source_sha256": source_hashes(), "protocol_sha256": sha(INPUT_ROOT / "PROTOCOL.md"),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "execution": {"workers_max": 2, "BLAS_threads": 1, "all_outcomes_retained": True},
        "theorem_scope": "Fixed-model bias-qualified pilot mixture and original adaptive-power qualifications; no inherited retained-moment certificate.",
        "original_confirmation_configuration_sha256": sha(INPUT_ROOT / "original_confirmation_configuration.json"),
        "original_development_configuration_sha256": sha(INPUT_ROOT / "original_development_configuration.json"),
    }


def cell_id(sigma, task, cap):
    return f"s{str(sigma).replace('.', 'p')}_{task}_b{str(cap).replace('.', 'p')}"


def freeze_development():
    config_path = ROOT / "development_config.json"
    if config_path.exists():
        raise FileExistsError(config_path)
    recipes = []
    for sigma in [.3, .5]:
        for task in ["coarse", "fine"]:
            for cap in [.05, .1]:
                cell = cell_id(sigma, task, cap)
                for source, pilot, ratio in PPSSL_TUPLES:
                    ident = f"{cell}__ppssl_s{source}_p{pilot}_r{int(ratio)}"
                    recipes.append({
                        "recipe_id": ident, "cell_id": cell, "feature_sigma": sigma,
                        "ontology": task, "reference_budget_fraction": cap,
                        "budget_fraction": cap, "family": "joint_PPSSL", "candidate": False,
                        "method": {"policy": "ppssl_safe", "source": source,
                                   "pilot_n": pilot, "unlabeled_ratio": ratio},
                        "multipliers": MULTIPLIERS, "selected_role": "joint_PPSSL",
                    })
    cfg = {**base_config(), "study": "joint_ppssl_development_20261208",
           "phase": "development", "seeds": list(range(7101, 7109)),
           "round_grid": ROUND_GRID, "recipes": recipes,
           "acquisition_tuples": PPSSL_TUPLES, "expected_banks": 1152,
           "expected_trajectories": 5760, "expected_checkpoint_rows": 63360,
           "selection": "Joint mean development CE over source, pilot, ratio, multiplier and checkpoint; complete CPU, rounds and stable setting identifier break exact ties; select only after all records complete.",
           "future_confirmation_seeds": list(range(8801, 8881)),
           "future_confirmation_world_count_fixed": 80,
           "future_analysis": {"bootstrap_replicates": 20000, "bootstrap_seed": 202612088801,
                               "primary_family_size": 32, "mixture_family_size": 8,
                               "method": "Paired whole-world maximum absolute centered bootstrap mean divided by original standard error, 95th percentile using higher; constant coordinates flagged without inferential claims."}}
    write_json(config_path, cfg)
    print(json.dumps({"frozen": str(config_path), "sha256": sha(config_path),
                      "banks": 1152, "trajectories": 5760, "checkpoint_rows": 63360}), flush=True)


def load_config(phase):
    path = ROOT / f"{phase}_config.json"
    cfg = json.loads(path.read_text())
    if cfg["source_sha256"] != source_hashes():
        raise ValueError("Experiment source changed after freeze")
    if cfg["protocol_sha256"] != sha(INPUT_ROOT / "PROTOCOL.md"):
        raise ValueError("Protocol changed after freeze")
    cfg["_sha"] = sha(path)
    if phase == "confirmation":
        for name, value in cfg["selection_provenance"].items():
            source = INPUT_ROOT / name.removeprefix("input:") if name.startswith("input:") else ROOT / name
            if sha(source) != value:
                raise ValueError("Frozen selection provenance changed")
    return cfg


def context(seed, sigma, cfg):
    world = FeatureOverlapWorld(seed, feature_sigma=sigma)
    X = tuple(v.features for v in world.public_train)
    TX = tuple(v.features for v in world.public_test)
    p = np.full(8, 1 / 8)
    public = FederatedFeatures(X, TX, p)
    menu = build_unknown_family_menu(8, K=12, groups=4,
        price_multipliers=np.array([v.source_prices[0] / 40 for v in world.public_train]),
        family_rates=cfg["family_rates"], fine_profiles=cfg["fine_profiles"])
    return {"seed": seed, "X": X, "TX": TX, "p": p, "public": public, "menu": menu,
            "labels": world.evaluator_labels("train"), "testlabels": world.evaluator_labels("test"),
            "truth": np.random.default_rng(np.random.SeedSequence([seed, 91024])).integers(menu.n_hypotheses, size=8),
            "feature_sha": feature_digest(public),
            "whole_gold": sum(len(x) * g for x, g in zip(X, menu.gold_prices))}


def run_bank(ctx, recipe, cfg, out):
    key = f"{ctx['seed']}_{recipe['recipe_id']}"
    bank_path = out / "banks" / f"{key}.json.gz"
    if bank_path.exists():
        paid = read_gzip(bank_path)
        if paid["configuration_sha256"] != cfg["_sha"] or paid["recipe"] != recipe:
            raise ValueError("Acquisition-bank lock changed")
    else:
        paid, _ = core.acquire(ctx, recipe, cfg)
        paid["configuration_sha256"] = cfg["_sha"]
        write_gzip(bank_path, paid)
    C = np.eye(12) if recipe["ontology"] == "fine" else COARSE
    rows = []
    physical_continuation = 0.
    for multiplier in recipe["multipliers"]:
        suffix = "reference" if multiplier is None else "gamma" + str(multiplier).replace(".", "p")
        key_variant = key + "__" + suffix
        record_path = out / "trajectories" / f"{key_variant}.json.gz"
        model_path = out / "trajectories" / f"{key_variant}.npz"
        if record_path.exists() and model_path.exists():
            record = read_gzip(record_path)
            if (record["configuration_sha256"] != cfg["_sha"]
                or record["bank_sha256"] != sha(bank_path)
                or record["models_sha256"] != sha(model_path)):
                raise ValueError("Saved trajectory lock mismatch")
            rows.extend(record["summaries"])
            continue
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        variant_packet = json.dumps({"multiplier": multiplier, "cap": recipe["budget_fraction"],
            "nominal_rule": "uniform16_public_pooling"}, separators=(",", ":")).encode()
        inherited = {**paid["prefix"], "logical_bytes": paid["prefix"]["logical_bytes"] + len(variant_packet)}
        if recipe["candidate"]:
            op = build_historical_recycled(ctx["public"], paid, multiplier=multiplier,
                                           candidate_cap=recipe["budget_fraction"])
        elif recipe["method"]["policy"] == "ppssl_safe":
            op = build_blended_ppssl(ctx["public"], paid, C, multiplier=multiplier,
                                    cap=recipe["budget_fraction"])
        else:
            op = build_reference_operator(ctx["public"], paid)
        rounds = [recipe["selected_rounds"]] if cfg["phase"] == "confirmation" else cfg["round_grid"]
        trainer = train_blended_ppssl if recipe["method"]["policy"] == "ppssl_safe" else train_common
        models, timing, history = trainer(op, rounds, inherited=inherited,
            replay_cpu_start=cpu_start, replay_wall_start=wall_start)
        physical_continuation += time.process_time() - cpu_start
        role = recipe["selected_role"]
        if cfg["phase"] == "confirmation" and recipe["candidate"] and multiplier == 0.:
            role = "candidate_zero_mixture"
        eval_start = time.process_time()
        part = []
        for t, W in models.items():
            ev = evaluate(W, ctx["TX"], ctx["testlabels"], C, ctx["p"])
            row = {"seed": ctx["seed"], "cell_id": recipe["cell_id"],
                "feature_sigma": recipe["feature_sigma"], "ontology": recipe["ontology"],
                "reference_budget_fraction": recipe["reference_budget_fraction"],
                "budget_fraction": recipe["budget_fraction"], "recipe_id": recipe["recipe_id"],
                "family": recipe["family"], "candidate": recipe["candidate"], "selected_role": role,
                "multiplier": multiplier, "setting_id": recipe["recipe_id"] + "__" + suffix,
                "trajectory_id": key_variant, "source": recipe["method"].get("source"),
                "pilot_n": recipe["method"].get("pilot_n"),
                "unlabeled_ratio": recipe["method"].get("unlabeled_ratio"),
                "expenditure": paid["resources"]["total_cost"],
                "paid_gold": paid["resources"]["new_gold_labels"],
                "tool_calls": paid["resources"]["fresh_tool_calls"],
                "acquisition_process_seconds": paid["prefix"]["process_seconds"],
                "acquisition_elapsed_seconds": paid["prefix"]["elapsed_seconds"],
                "acquisition_logical_bytes": paid["prefix"]["logical_bytes"],
                **timing[t], **{k: ev[k] for k in ["cross_entropy", "accuracy", "macro_recall", "macro_f1", "brier", "ece_10_bins"]}}
            row["primary_J"] = row["expenditure"] + 10 * row["complete_process_seconds"] + 1e-6 * row["complete_logical_bytes"]
            part.append(row)
        temporary = model_path.with_name(model_path.name + ".tmp")
        temporary.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **{f"W_{t}": W for t, W in models.items()})
        os.replace(temporary, model_path)
        record = {"configuration_sha256": cfg["_sha"], "bank_sha256": sha(bank_path),
            "models_sha256": sha(model_path), "bank_file": bank_path.name,
            "operator": op.record, "summaries": part, "power_history": history,
            "evaluation_cpu_seconds": time.process_time() - eval_start,
            "theorem_scope": cfg["theorem_scope"]}
        write_gzip(record_path, record)
        rows.extend(part)
    return rows, physical_continuation


def run_world(payload):
    seed, sigma, cfg, out_string = payload
    out = Path(out_string)
    if seed not in cfg["seeds"] or sigma not in cfg["feature_sigmas"]:
        raise ValueError("Undeclared world")
    cpu_start, wall_start = time.process_time(), time.perf_counter()
    ctx = context(seed, sigma, cfg)
    recipes = [r for r in cfg["recipes"] if r["feature_sigma"] == sigma]
    order = np.random.default_rng(np.random.SeedSequence([seed, int(100 * sigma), 202612088801])).permutation(len(recipes))
    rows, continuation = [], 0.
    for number, k in enumerate(order):
        part, measured = run_bank(ctx, recipes[k], cfg, out)
        rows.extend(part)
        continuation += measured
        print(json.dumps({"phase": cfg["phase"], "seed": seed, "sigma": sigma,
                          "completed_banks": number + 1, "total_banks": len(recipes),
                          "recipe_id": recipes[k]["recipe_id"]}), flush=True)
    receipt = {"seed": seed, "sigma": sigma, "new_continuation_cpu_seconds": continuation,
               "invocation_cpu_seconds": time.process_time() - cpu_start,
               "invocation_wall_seconds": time.perf_counter() - wall_start,
               "world_feature_sha256": ctx["feature_sha"], "rows": len(rows)}
    write_json(out / "world_receipts" / f"{seed}_{sigma}.json", receipt)
    return rows, receipt


def run(phase, workers):
    if workers not in (1, 2):
        raise ValueError("At most two single-thread workers")
    cfg = load_config(phase)
    if phase == "confirmation" and not (ROOT / "CONFIRMATION_APPROVED.json").exists():
        raise ValueError("Root review receipt required before new confirmation")
    out = SCRATCH / phase
    for name in ("banks", "trajectories", "world_receipts"):
        (out / name).mkdir(parents=True, exist_ok=True)
    write_json(out / "configuration.json", {k: v for k, v in cfg.items() if k != "_sha"})
    start = time.perf_counter()
    payloads = [(seed, sigma, cfg, str(out)) for seed in cfg["seeds"] for sigma in cfg["feature_sigmas"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = list(pool.map(run_world, payloads))
    rows = [r for part, _ in groups for r in part]
    if len(rows) != cfg["expected_checkpoint_rows"]:
        raise ValueError(f"Incomplete grid: {len(rows)} rows")
    if len({(r["trajectory_id"], r["rounds"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate endpoints")
    banks = sorted((out / "banks").glob("*.json.gz"))
    trajectories = sorted((out / "trajectories").glob("*.json.gz"))
    if len(banks) != cfg["expected_banks"] or len(trajectories) != cfg["expected_trajectories"]:
        raise ValueError("Incomplete bank/trajectory records")
    dest = ROOT / phase
    dest.mkdir(parents=True, exist_ok=True)
    write_gzip(dest / "all_rows.json.gz", rows)
    pd.DataFrame(rows).to_csv(dest / "all_rows.csv.gz", index=False, compression="gzip")
    index = {str(p.relative_to(out)): sha(p) for p in banks + trajectories + sorted((out / "trajectories").glob("*.npz"))}
    write_gzip(dest / "raw_record_index.json.gz", index)
    acquisition_cpu = sum(read_gzip(p)["prefix"]["process_seconds"] for p in banks)
    manifest = {"complete": True, "phase": phase, "configuration_sha256": cfg["_sha"],
        "banks": len(banks), "trajectories": len(trajectories), "checkpoint_rows": len(rows),
        "driver_wall_seconds_this_invocation": time.perf_counter() - start,
        "acquisition_cpu_seconds_across_unique_banks": acquisition_cpu,
        "new_continuation_cpu_seconds_this_invocation": sum(g[1]["new_continuation_cpu_seconds"] for g in groups),
        "all_rows_sha256": sha(dest / "all_rows.json.gz"), "source_sha256": source_hashes(),
        "world_receipts": [g[1] for g in groups], "all_prespecified_outcomes_retained": True,
        "raw_records_reconstruction": "Original acquisition outputs and all trajectories in raw scratch; compact persistent models/receipts packaged separately; deterministic seeds and byte-preserved scientific source retained.",
        "method_clocks_exclude": "world generation, evaluation, result serialization and research-driver orchestration"}
    write_json(dest / "manifest.json", manifest)
    print(json.dumps({"complete": phase, "rows": len(rows), "banks": len(banks),
                      "wall_seconds": manifest["driver_wall_seconds_this_invocation"]}), flush=True)


def select():
    cfg = load_config("development")
    directory = ROOT / "development"
    manifest = json.loads((directory / "manifest.json").read_text())
    if not manifest["complete"] or manifest["configuration_sha256"] != cfg["_sha"]:
        raise ValueError("Complete locked development required")
    data = pd.DataFrame(read_gzip(directory / "all_rows.json.gz"))
    keys = ["cell_id", "recipe_id", "setting_id", "source", "pilot_n", "unlabeled_ratio", "multiplier", "rounds"]
    summary = data.groupby(keys, dropna=False).agg(
        mean_ce=("cross_entropy", "mean"), mean_complete_cpu=("complete_process_seconds", "mean"),
        mean_acquisition=("expenditure", "mean"), mean_J=("primary_J", "mean"),
        worlds=("seed", "nunique")).reset_index()
    if len(summary) != 7920 or not (summary.worlds == 8).all():
        raise ValueError("Joint selection grid incomplete")
    summary.to_csv(directory / "joint_grid_summary.csv.gz", index=False, compression="gzip")
    chosen = summary.sort_values(["cell_id", "mean_ce", "mean_complete_cpu", "rounds", "setting_id"]).groupby("cell_id", sort=True).head(1)
    if len(chosen) != 8:
        raise ValueError("One recipe per declared condition required")
    records = chosen.to_dict("records")
    write_json(directory / "selection.json", {"joint_selection": records,
        "development_configuration_sha256": cfg["_sha"], "development_scores_sha256": sha(directory / "all_rows.json.gz"),
        "all_7920_recipes_considered": True, "selected_after_complete_grid": True,
        "no_confirmation_world_generated": True})
    chosen.to_csv(directory / "selected_recipes.csv", index=False)
    print(chosen[["cell_id", "source", "pilot_n", "unlabeled_ratio", "multiplier", "rounds", "mean_ce"]].to_string(index=False))


def freeze_confirmation():
    target = ROOT / "confirmation_config.json"
    if target.exists():
        raise FileExistsError(target)
    dev = load_config("development")
    selected = json.loads((ROOT / "development" / "selection.json").read_text())
    old = json.loads((INPUT_ROOT / "original_confirmation_configuration.json").read_text())
    recipes = []
    for old_recipe in old["recipes"]:
        if old_recipe["selected_role"] not in ("candidate", "empirical_gold"):
            continue
        recipe = copy.deepcopy(old_recipe)
        if recipe["candidate"]:
            if recipe["multipliers"] == [0.]:
                raise ValueError("Original candidate mixture must be nonzero for declared ablation")
            recipe["multipliers"].append(0.)
        recipes.append(recipe)
    for choice in selected["joint_selection"]:
        recipe = copy.deepcopy(next(r for r in dev["recipes"] if r["recipe_id"] == choice["recipe_id"]))
        recipe["multipliers"] = [choice["multiplier"]]
        recipe["selected_rounds"] = int(choice["rounds"])
        recipe["selected_setting_id"] = choice["setting_id"]
        recipes.append(recipe)
    if len(recipes) != 24:
        raise ValueError("Expected candidate/gold/joint-PPSSL in every cell")
    provenance_names = ["development_config.json", "development/selection.json", "development/manifest.json",
                        "development/all_rows.json.gz", "preflight.json"]
    cfg = {**base_config(), "study": "joint_ppssl_confirmation_20261208", "phase": "confirmation",
        "seeds": list(range(8801, 8881)), "round_grid": ROUND_GRID, "recipes": recipes,
        "expected_banks": 1920, "expected_trajectories": 2560, "expected_checkpoint_rows": 2560,
        "selection_provenance": {**{name: sha(ROOT / name) for name in provenance_names},
                                 "input:original_confirmation_configuration.json": sha(INPUT_ROOT / "original_confirmation_configuration.json")},
        "uncertainty": dev["future_analysis"],
        "primary_contrasts": "Eight candidate-minus-gold and eight candidate-minus-joint-PPSSL CE contrasts and their 16 primary-J contrasts; all 32 in one simultaneous family.",
        "secondary_mixture_contrasts": "Eight same-bank candidate-minus-zero-mixture CE contrasts at identical original candidate checkpoints, separately simultaneous over eight coordinates. No labels removed and no whole-calibration attribution.",
        "independent_worlds": "8801--8880; never used for development; original7801--7880 outcomes remain immutable.",
        "outcome_commitment": "Keep every world, condition, comparator, adverse result and constant contrast; no extension, stopping, retuning, replacement or primary-price change based on new outcomes.",
        "execution_scope": "Candidate/gold recipes copied unchanged; new reference selected only from the frozen18-by5-by11 development menu. Shared acquired bank supplies the candidate's zero-mixture ablation; hypothetical standalone resources each include its full acquisition prefix."}
    write_json(target, cfg)
    print(json.dumps({"frozen": str(target), "sha256": sha(target), "banks": 1920, "trajectories": 2560}), flush=True)


def main():
    parser = argparse.ArgumentParser(parents=[_location_parser])
    parser.add_argument("command", choices=["freeze-development", "development", "select", "freeze-confirmation", "confirmation"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.command == "freeze-development": freeze_development()
    elif args.command == "select": select()
    elif args.command == "freeze-confirmation": freeze_confirmation()
    else: run(args.command, args.workers)


if __name__ == "__main__":
    main()
