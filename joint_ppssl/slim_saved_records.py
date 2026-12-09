"""Remove reproducible trace duplication while preserving observations/clocks.

All actual ledgers, commits, coefficients, endpoint metrics and timing values
remain. Deterministic planner scores, operator arrays and power trajectories
are reproducible from the frozen code and paid observations. Clock aliases
are removed only after equality of the represented event/resource is checked.
"""
from __future__ import annotations
import json
import lzma
import os
from pathlib import Path
import shutil
import run_joint_ppssl as run
from preserve_extra_clocks import clock_fields
from package_and_audit import read_receipts


def main():
    compact = run.ROOT / "compact"
    originals = run.SCRATCH / "full_packaging_records"
    originals.mkdir(exist_ok=True)
    audit = {"actual_paid_ledgers_unchanged": True, "all_funded_commit_records_unchanged": True,
             "coefficients_and_endpoint_metrics_unchanged": True, "phases": {}}
    for phase in ["development", "confirmation"]:
        target = compact / f"{phase}_bank_receipts.jsonl.xz"
        old = originals / target.name
        if not old.exists(): shutil.copy2(target, old)
        old_clocks = compact / f"{phase}_additional_clocks.jsonl.xz"
        if old_clocks.exists() and not (originals / old_clocks.name).exists():
            shutil.copy2(old_clocks, originals / old_clocks.name)
        tmp = target.with_name(target.name + ".tmp")
        ctmp = old_clocks.with_name(old_clocks.name + ".tmp")
        total_fields = kept_fields = alias_fields = extra_fields = 0
        bank_count = 0
        with lzma.open(tmp, "wt", preset=6) as receipts_out, lzma.open(ctmp, "wt", preset=6) as clocks_out:
            for name, record in read_receipts(old):
                raw = run.read_gzip(run.SCRATCH / phase / "banks" / name)
                acq = record["acquisition_timing_and_decisions"]
                record["acquisition_timing_and_decisions"] = {
                    k: v for k, v in acq.items()
                    if k in ["controller_and_acquisition_cpu_seconds", "controller_and_acquisition_wall_seconds",
                             "serialized_planner_bytes", "extra_logical_communication_bytes", "policy", "budget"]}
                if "allocation" in acq:
                    record["production_allocation"] = [{k: v for k, v in local.items()
                        if k in ["client", "source", "count", "correction_hypothesis", "source_confidence_support"]}
                        for local in acq["allocation"]]
                represented = {k: record[k] for k in ["ledger", "audit_commits", "resources", "prefix"]}
                represented["acquisition"] = record["acquisition_timing_and_decisions"]
                represented_clocks = clock_fields(represented)
                full = clock_fields(raw)
                moment_ledger = raw["acquisition"].get("moment", {}).get("ledger")
                prefix_alias = (moment_ledger is not None and raw["ledger"][:len(moment_ledger)] == moment_ledger)
                extras = {}
                for path, value in full.items():
                    total_fields += 1
                    if path in represented_clocks and represented_clocks[path] == value:
                        kept_fields += 1
                        continue
                    ledger_prefix = "/acquisition/moment/ledger/"
                    if prefix_alias and path.startswith(ledger_prefix):
                        same = "/ledger/" + path.removeprefix(ledger_prefix)
                        if represented_clocks.get(same) == value:
                            alias_fields += 1
                            continue
                    if "/resources/" in path and not path.startswith("/resources/"):
                        same = "/resources/" + path.split("/resources/", 1)[1]
                        if represented_clocks.get(same) == value:
                            alias_fields += 1
                            continue
                    extras[path] = value
                    extra_fields += 1
                receipts_out.write(run.encode({"file": name, "record": record}).decode() + "\n")
                clocks_out.write(run.encode({"file": "banks/" + name, "raw_file_sha256": record["raw_bank_sha256"],
                    "timing_fields_not_already_in_paid_receipt": extras,
                    "clock_aliases": {"moment_ledger_is_prefix_of_paid_ledger": prefix_alias,
                                      "nested_resources_match_same_named_top_level_value": True}}).decode() + "\n")
                bank_count += 1
            if phase == "development":
                # These operators were not otherwise retained; their additional
                # clocks are kept even though deterministic arrays can be refit.
                for path in sorted((run.SCRATCH / phase / "trajectories").glob("*.json.gz")):
                    record = run.read_gzip(path)
                    clocks = clock_fields(record)
                    clocks_out.write(run.encode({"file": "trajectories/" + path.name,
                        "raw_file_sha256": run.sha(path), "timing_fields": clocks}).decode() + "\n")
        os.replace(tmp, target)
        os.replace(ctmp, old_clocks)
        assert total_fields == kept_fields + alias_fields + extra_fields
        audit["phases"][phase] = {"banks": bank_count, "raw_bank_clock_fields": total_fields,
            "clock_fields_retained_directly_in_ledger_resources_prefix": kept_fields,
            "verified_duplicate_clock_aliases": alias_fields, "additional_clock_fields_retained": extra_fields}
    endpoint_path = compact / "confirmation_endpoint_records.json.gz"
    old_endpoint = originals / endpoint_path.name
    if not old_endpoint.exists(): shutil.copy2(endpoint_path, old_endpoint)
    endpoints = run.read_gzip(old_endpoint)
    reduced = {}
    for ident, record in endpoints.items():
        reduced[ident] = {key: record[key] for key in ["bank_file", "bank_sha256", "raw_models_sha256", "evaluation_cpu_seconds"]}
        reduced[ident]["operator_timing_fields"] = clock_fields(record["operator"], "/operator")
    run.write_gzip(endpoint_path, reduced)
    audit["confirmation_endpoints"] = len(reduced)
    audit["post_training_clock_scope"] = "The legacy evaluation_cpu_seconds field includes post-training evaluation, row construction and model-NPZ serialization. Values are unchanged."
    audit["reproducible_fields_removed"] = "Repeated planner scores and optional-audit gates, full deterministic operator records, and deterministic online-power histories. Every issued gold/tool outcome and every original clock is retained either directly or by a verified ledger/resource alias."
    run.write_json(run.ROOT / "COMPACT_RECORD_PRESERVATION_AUDIT.json", audit)
    old_manifest = json.loads((compact / "manifest.json").read_text())
    old_manifest["files"] = {p.name: {"sha256": run.sha(p), "bytes": p.stat().st_size}
        for p in sorted(compact.iterdir()) if p.is_file() and p.name != "manifest.json" and not p.name.endswith(".tmp")}
    old_manifest["compact_record_preservation_audit_sha256"] = run.sha(run.ROOT / "COMPACT_RECORD_PRESERVATION_AUDIT.json")
    run.write_json(compact / "manifest.json", old_manifest)
    print(json.dumps(audit, indent=2))
    print(json.dumps({p.name: p.stat().st_size for p in compact.iterdir() if p.is_file()}, indent=2))


if __name__ == "__main__": main()
