# Certified expenditure-to-radius study

This directory contains the self-contained implementation, prospective lock, complete saved metrics, manuscript fragments and compact scientific records for the 32-world certified acquisition study. The study concerns a fixed finite-training-pool task moment. It does not use held-out prediction outcomes to choose a policy, radius, stopping decision or reported subset.

## Portable contents

- `protocol_frozen.json` specifies all confirmation seeds, radii, budgets, policies, confidence allocations, environment and source hashes. Its SHA256 is `a4d17300260f63955b84e265b0e253db91152b6382747d3e3f843f8a9bb4b151`.
- `PROTOCOL_AND_CERTIFICATES.md` gives the complete prospective method and certificate contract. `CONFIRMATION_AUTHORIZATION.json` records the independent release of that exact lock. Every source and supporting-file hash remains unchanged after confirmation.
- The top-level Python files and `vendor/` are the full executable source closure. `source_provenance.json` records the origin of copied implementation components; historical workspace paths in that provenance are descriptive and are not needed to execute the code.
- `confirmation_metrics/` contains all 3,456 policy/task/radius/epoch decisions, configuration, resource records, computed summaries and execution manifest. These files suffice to reproduce every aggregate without generating worlds.
- The original `CERTIFIED_SCIENTIFIC_RECORDS.tar.xz` scientific projection contains the 32 complete scientific world traces, their selected plans, certificates, moments, all paid query identities/outcomes/repeats/tariffs, and aggregate policy/setup clocks. It also contains the saved metrics and an internal `COMPACTION_MANIFEST.json` with original and projected world hashes.
- The compact traces omit only per-ledger-event `cpu_seconds`, `wall_seconds` and `serialized_bytes`. Aggregate policy CPU, wall time and logical payload, plus setup clocks, are retained. The archive is a documented scientific projection; it cannot restore omitted raw event microtimings. Original full raw traces were preserved separately in scratch.
- `CERTIFIED_SCIENTIFIC_RECORDS.receipt.json` records the original scientific-container hash and preservation scope. The portable package supplies its 38 exact member files through `../data/CERTIFIED_COLUMNS.sci` and its adjacent pack manifest; the original tar container is not duplicated. See the root README for restoration and independent audit commands. `SCIENCE_ARCHIVE_RECOMPRESSION.json` verifies that stronger compression changed no uncompressed tar byte. The original tar archive is 17,695,184 bytes. The delivered member-preserving representation is 15,867,318 bytes and restores 427,262,504 bytes. The recorded earlier tar hash and the delivered representation hash identify different containers with identical scientific member bytes.
- `FINAL_CHECKS.json` contains the pre-freeze exact residual-variance enumeration, rounded allocation and gold-retention checks. `CONFIRMATION_INDEPENDENT_AUDIT.json` records the independent reconstruction of every fresh moment and check of all paid events, selected bounds, original normalization and retained resources. `CONFIRMATION_SAVED_REPLAY_CHECK.json` records byte-identical analysis replay from saved metrics.
- `revision_certified_method.tex`, `revision_certified_proof.tex` and `integration/revision_certified_results.tex` are the manuscript fragments. The last file includes the substantive interpretation and both complete nine-policy tables. The remaining `integration/` tables and CSV files provide every prespecified cell, paired uncertainty contrast, coverage count and resource summary.
- `finite_policy_comparison.json` contains all seven exact finite comparisons, including the LP solutions, per-world risks, policy flows and adverse heuristic gaps. The restriction concerns this particular zero-defect/SRS/second-moment-Markov rule; it is not a claimed separation between certification generally and worldwise risk.

Development directories preserve previously exposed implementation checks. They are not confirmation evidence and are unnecessary in a minimal portable release. Do not combine their worlds with the prospective results.

## Reproduce aggregates from saved records

The recorded environment is Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and threadpoolctl 3.6.0. The analysis mode imports the source closure but generates no worlds and performs no new evidence queries, fitting or policy selection. From any directory, substitute the actual locations for `CERTIFIED_ROOT` and `REPLAY`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python CERTIFIED_ROOT/run_certified_study.py --root CERTIFIED_ROOT --input CERTIFIED_ROOT/confirmation_metrics --output REPLAY --mode analyze
python CERTIFIED_ROOT/render_certified_report.py --input REPLAY --output REPLAY/integration
python CERTIFIED_ROOT/finite_policy_comparison.py --output REPLAY/finite_policy_comparison.json
```

The first command reproduces `config.json`, `all_rows.json`, `summary.json` and `world_compute_records.json` byte for byte. The second creates the numeric tables/CSV files and a mechanical report. Its generated results prose is intentionally generic; the manuscript's enriched interpretation is the supplied `integration/revision_certified_results.tex`. The finite LP values and policy/risk records reproduce deterministically; freshly measured solver elapsed times need not match the original timings.

Use a distinct output directory. Reanalysis does not require the large trace archive. For detailed record inspection, restore the supplied scientific representation into a directory with sufficient space; the internal compaction manifest identifies every projected world and its SHA256. The existing configuration and source closure also support an optional fresh rerun under the recorded authorization, but that is not needed to reproduce the saved tables and would create a separate execution with new timing measurements.

## Interpretation boundaries

Success means that the executed policy returned a recorded moment radius no greater than the requested radius while respecting its cumulative tariff cap. A failed attempt is retained with all incurred audit cost; low spending on a failure is not an efficiency claim. The whole-run 0.05 allowance applies separately to each policy/task/radius trajectory across its two epochs, not simultaneously to the entire comparison grid. Bootstrap intervals resample whole worlds and are pointwise descriptive intervals. No global cost-optimality, exact integer allocation, universal covariance-method dominance or held-out prediction improvement is claimed.

The funded covariance comparator is motivated by the observation-pattern and covariance allocation problem in Cowen-Breen et al., *Multiple-Prediction-Powered Inference*, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/file/d79ead018586772763ee1e486bd12b3a-Paper-Conference.pdf. It uses a paid 16-row pilot per client, a restricted paired-residual/singleton pattern, scalar proxy powers and the same finite-dictionary certificate. It is not a reproduction of unrestricted MultiPPI or a use of its asymptotic guarantees.
