"""Freeze the approved5,152 paid-bank replay trajectories before fitting."""
from __future__ import annotations
import json
from run_pilot_recycling_development import ROOT, sha, hashes


def build_config():
    studies = ("kais_paired_control_development_01", "kais_feature_overlap_development_01",
               "kais_overlap_early_replay_01")
    parents = {}
    for study in studies:
        directory = ROOT / "results" / study
        cfg, man = directory / "config.json", directory / "manifest_7101_7108.json"
        config, manifest = json.loads(cfg.read_text()), json.loads(man.read_text())
        if not manifest["complete"] or config["seeds"] != list(range(7101, 7109)):
            raise ValueError("Complete original exposed-development parents required")
        parents[study] = {"configuration_path": str(cfg.relative_to(ROOT)), "configuration_sha256": sha(cfg),
                          "manifest_path": str(man.relative_to(ROOT)), "manifest_sha256": sha(man),
                          "config": config}
    banks, jobs = [], []

    def register(study, seed, sigma, task, cap, reference_cap, name, family, kind, filename, setting,
                 recipe=None, early=False):
        directory = ROOT / "results" / study
        prefix = "pc" if study == studies[0] else "old"
        bank_id = prefix + "__" + filename
        record, arrays = directory / (filename + ".json.gz"), directory / (filename + ".npz")
        entry = {"bank_id": bank_id, "parent_study": study, "seed": seed, "feature_sigma": sigma,
                 "ontology": task, "budget_fraction": cap, "reference_budget_fraction": reference_cap,
                 "name": name, "kind": kind, "parent_selection_family": family,
                 "parent_configuration_sha256": parents[study]["configuration_sha256"],
                 "record_path": str(record.relative_to(ROOT)), "record_sha256": sha(record),
                 "array_path": str(arrays.relative_to(ROOT)), "array_sha256": sha(arrays)}
        if recipe is not None: entry["parent_recipe"] = recipe
        if early:
            d = ROOT / "results" / studies[2]
            er, ea = d / (filename + ".json.gz"), d / (filename + ".npz")
            entry.update(early_record_path=str(er.relative_to(ROOT)), early_record_sha256=sha(er),
                         early_array_path=str(ea.relative_to(ROOT)), early_array_sha256=sha(ea))
        banks.append(entry)
        multipliers = [0., .5, 1., 1.5, 2.] if kind == "recycled_control" else [None]
        for multiplier in multipliers:
            suffix = "__gamma" + str(multiplier).replace('.', 'p') if multiplier is not None else "__common"
            jobs.append({"job_id": bank_id + suffix, "parent_bank_id": bank_id, "kind": kind,
                         "multiplier": multiplier, "name": name + suffix,
                         "setting_id": prefix + "__" + setting + suffix,
                         "selection_family": family})

    pc = parents[studies[0]]["config"]
    for seed in pc["seeds"]:
        for recipe in pc["recipes"]:
            control = recipe["engine"] == "paired_control"
            register(studies[0], seed, recipe["feature_sigma"], recipe["ontology"],
                     recipe["budget_fraction"], recipe["reference_budget_fraction"], recipe["name"],
                     "recycled_" + recipe["selection_family"] if control else "standard_PPSSL",
                     "recycled_control" if control else "standard_PPSSL",
                     f"{seed}_{recipe['recipe_id']}", recipe["recipe_id"], recipe=recipe)
    old = parents[studies[1]]["config"]
    family_map = {"full": "calibrated_adaptive", "no_transfer": "calibrated_no_transfer",
                  "fixed_source": "calibrated_fixed", "empirical_gold": "empirical_gold",
                  "safe_PPSSL": "standard_PPSSL", "trusted_reference": "full_gold_reference"}
    for seed in old["seeds"]:
        for sigma in old["feature_sigmas"]:
            for task in old["ontologies"]:
                specs = [(b, m) for b in old["budget_fractions"] for m in old["methods"]]
                specs.append((1., old["trusted_reference"]))
                for cap, method in specs:
                    setting = f"s{str(sigma).replace('.', 'p')}_{task}_b{str(cap).replace('.', 'p')}_{method['name']}"
                    register(studies[1], seed, sigma, task, cap, cap, method["name"],
                             family_map[method["selection_family"]],
                             "standard_PPSSL" if method["policy"] == "ppssl_safe" else "historical_paired",
                             f"{seed}_{setting}", setting, recipe=method, early=True)
    if (len(banks) != 2336 or len(jobs) != 5152
            or sum(j["kind"] == "recycled_control" for j in jobs) != 3520
            or len({j["job_id"] for j in jobs}) != len(jobs)):
        raise AssertionError("Approved replay counts changed")
    for value in parents.values(): value.pop("config")
    return {
        "study": "kais_pilot_recycling_development_01", "frozen_development": True,
        "frozen_final": False, "seeds": list(range(7101, 7109)), "feature_sigmas": [.30, .50],
        "round_grid": [1, 2, 5, 10, 20, 40, 75, 150, 300, 600, 1200],
        "gamma_multipliers": [0., .5, 1., 1.5, 2.], "candidate_caps": [.049, .099],
        "reference_caps": [.05, .10], "paid_banks": banks, "jobs": jobs,
        "expected_trajectories": 5152, "expected_checkpoint_rows": 56672,
        "expected_recycled_trajectories": 3520, "expected_standard_PPSSL_references": 1152,
        "expected_other_historical_references": 480, "new_acquisitions": 0,
        "parent_provenance": parents, "source_sha256": hashes(), "minimum_free_bytes": 600_000_000,
        "gamma_rule": "clip(multiplier*m*(N-floor(cap*N))/((N-m)*floor(cap*N)),0,1), N1024 and original uniform m16; public cap only",
        "estimator": "gamma*initial_uniform_pilot_gradient + (1-gamma)*original_fixed_local_paired_control_gradient",
        "theorem_scope": "Unconditional fixed-W mean and orthogonal pilot/control errors; not conditional-on-pilot unbiasedness or reused-iterate convergence",
        "pooling_scope": "Exact ordinary pooled-gold recovery only when no additional audit labels exist and the actual pilot+residual count equals the nominal public count; otherwise gamma_pool is only a fixed reference",
        "eligibility": "Only the704 original fixed-local-power banks; no recycling of online-power or biased historical calibrated-paired operators",
        "common_engine": "Batched probability evaluation, local centered residuals, declared client accumulation; each reference retains its exact update/decoder/step and receives fresh measured setup/training",
        "recovery": {"absolute_model_tolerance": 1e-6, "absolute_power_tolerance": 1e-5,
                     "check_all_checkpoints": True, "record_bitwise_flags": True,
                     "scope": "Floating-point regrouping qualification is disclosed for every unchanged bank; no predictive data determines the tolerance"},
        "selection": "After the entire replay, select each family on the common11 checkpoints and declared gamma library by development mean CE, then complete computation, rounds and setting_id",
        "strong_references": "All original calibrated-adaptive/fixed/no-transfer/gold/full-census banks, original source0/1 PPSSL pilot4 ratio2, expanded all4-source PPSSL pilots8/16 ratios1/4",
        "resources": "Each hypothetical method inherits every original acquisition/calibration/planning charge with its original measured scope; obsolete final setup/training are removed and replaced by its own continuous new setup/training/delivery clock and payload",
        "logical_communication": "Simulated local gradient/model and Gram payloads, not measured network traffic. Gamma is deterministic public metadata; no new purchased records or fresh outcome claims.",
        "descriptive_prices": {"process_seconds": [0., 1., 10., 100., 1000.], "logical_bytes": [0., 1e-6, 1e-4]},
        "no_new_confirmation_authorized": True, "completed_confirmation_unchanged": True,
        "report_destination": "Separate research report with a journal-inclusion verdict; unsuccessful development excluded from paper and appendix, complete records retained",
        "execution": {"workers_max": 4, "BLAS_threads": 1, "shared_host": True,
                      "resume": "Authenticate source/config/job/parent/record/array and completed attempt journal; preserve incomplete artifacts",
                      "analysis_only_after_all_trajectories": True},
    }


def main():
    config = build_config(); path = ROOT / "designs" / f"{config['study']}.json"
    if path.exists(): raise FileExistsError("Do not overwrite a frozen replay")
    path.write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"path": str(path), "sha256": sha(path), "trajectories": 5152,
                      "checkpoint_rows": 56672, "new_acquisitions": 0}))


if __name__ == "__main__": main()
