# Joint PP-SSL selection and independent synthetic confirmation

This self-contained addition jointly selects the complete declared PP-SSL recipe and compares the frozen policies on 80 new synthetic worlds. The original paper, original candidate/gold recipes and original 7801–7880 confirmation remain unchanged. Scientific simulator files are byte-preserved copies of the original source; new wrappers and storage codecs are identified separately.

## Design and results

`PROTOCOL.md` specifies the experiment. `development_config.json` freezes 18 acquisition tuples, five pilot-mixture multipliers and eleven checkpoints on development worlds 7101–7108. The tuples comprise all four sources with pilots 8/16 and sampling ratios 1/4, plus source 0 and source 1 with pilot 4 and ratio 2. This is the complete specified union, rather than every conceivable PP-SSL recipe. All 63,360 endpoint scores were completed before selection; seven of the eight joint selections differ from the earlier staged choices.

`development/selection.json` records that selection. `confirmation_config.json` keeps the old candidate and gold policies, inserts the joint PP-SSL choices, and fixes worlds 8801–8880. `CONFIRMATION_APPROVED.json` records independent review before their evaluation. The primary inference family comprises 16 paired candidate-minus-reference CE differences and the corresponding 16 assigned-cost differences. The bootstrap resamples whole worlds jointly across all 32 coordinates. All eight conditions are reported.

The 640 additional continuations remove only the extra uniform-pilot mixture on the same candidate bank at the same selected checkpoint. Pilot labels already retained in the base estimator remain, and the numerical step is recomputed under the same prescribed Gram-based rule. The eight CE contrasts have their own simultaneous family. This local component comparison does not compare separately optimized zero-mixture policies or remove calibration.

`reports/REPORT.md` gives every comparison. All 16 candidate/reference CE and assigned-cost mean differences are favorable, with approximate simultaneous support for both endpoints in all 16 comparisons. All eight local mixture CE contrasts also have favorable simultaneous bounds. These synthetic comparisons supply neither a certified moment radius nor adaptive-iterate unbiasedness.

## Reproduce the saved analysis

Use Python 3.12.16 and `source/requirements-synthetic-20261208.txt`. The original environment used NumPy 2.3.5 and zlib 1.3.2. Exact compressed-byte restoration checks the recorded gzip/NPZ hashes. It intentionally fails rather than silently weakening a frozen checksum if another compression implementation produces different bytes.

From the bundle directory:

```bash
python reproduce_saved.py --output REPLAY
python reproduce_saved.py --output REPLAY_AUDITED --audit --render
```

The first command restores authenticated endpoint records to a temporary directory and invokes the unchanged, prospectively locked `analyze_joint_ppssl.py`. It recomputes the complete development selection and all numerical tables from saved per-world records; it does not copy existing summaries. `--output` selects the destination. `--temporary-root` optionally selects a temporary parent directory. No historical workspace path is required.

`--audit` restores standard receipt/NPZ files and invokes the unchanged `package_and_audit.py`. That auditor independently recomputes the 7,920 full-recipe development means, checks all 3,072 paid-bank receipts, regenerates deterministic public worlds, rescores every one of the 2,560 saved coefficient arrays, and verifies all 640 same-bank mixture comparisons. It performs no acquisition or fitting. The original full audit obtained exactly zero discrepancy in CE, accuracy, macro recall, macro F1, Brier score and ECE. `--render` regenerates the figure from the newly computed simultaneous intervals.

`reports/` contains the full report, all 32 primary intervals, all eight mixture intervals, per-world comparison CSV, per-policy raw resources, all 15 resource-price scenarios, selected recipes and TeX. Restore original endpoint rows with:

```bash
python reproduce_saved.py --materialize-only --output RESTORED
```

This creates `RESTORED/development/all_rows.json.gz` and `RESTORED/confirmation/all_rows.json.gz`, canonical JSON lists of flat records. Rows identify seed, condition, role, source recipe, mixture, checkpoint, score, acquisition/continuation clocks, tariff, paid labels, logical bytes and assigned cost. Development has 63,360 rows; confirmation has 2,560. Restored gzip files must match their original frozen byte hashes exactly.

## Storage representation and provenance

`metrics_codec.py` stores flat endpoint columns without changing scalar types or IEEE-754 bits. Some redundant floating fields use deterministic predictions plus exact bitwise residuals. `archive_codec.py` separates nested JSON structure from fieldwise float streams and stores coefficient arrays as exact shuffled bytes. These are storage transformations introduced after analysis, not new estimators. Both codecs verify the original standard-file checksum after restoration. No value is rounded or omitted by the codecs.

| Compact file | Contents after exact restoration |
|---|---|
| `development_metrics.columns.xz` | All 63,360 development endpoint records and original clocks |
| `confirmation_metrics.columns.xz` | All 2,560 confirmation/ablation endpoint records and original clocks |
| `development_bank_receipts.archive.xz` | All 1,152 paid development bank receipts |
| `confirmation_bank_receipts.archive.xz` | All 1,920 paid confirmation bank receipts |
| `confirmation_models.archive.xz` | All 2,560 final coefficient arrays in the original named-array NPZ |
| `confirmation_endpoint_records.json.gz` | Bank/model linkage, post-training clocks and operator timing fields |
| `*_additional_clocks.jsonl.xz` | Remaining clock fields and verified aliases for duplicated timing records |

Paid receipts retain every issued gold/tool outcome, committed audit record, original client weight, resource total, acquisition prefix, logical byte count and discrete production allocation. A restored receipt file is streamed with Python's standard `lzma` module; each JSON line contains `file` and `record`. `compact/manifest.json` authenticates restored standard files. `ENCODING_MANIFEST.json` authenticates storage representations and their lossless verification.

Repeated planner scores, optional-audit gates, deterministic operator arrays and deterministic power histories are reconstructible from frozen source and recipes. Unselected development coefficient arrays are also reconstructible. Their original measured timing fields remain stored separately. No unique paid outcome or measured clock is intentionally omitted. `COMPACT_RECORD_PRESERVATION_AUDIT.json` documents clock alias checks; a nested pilot ledger is represented by its verified identical prefix in the paid ledger. Each phase's `raw_record_index.json.gz` retains original raw-file hashes. Regenerated time-bearing raw records contain new clocks; those must not replace the saved measurements.

`source/` contains the complete 29-module local scientific source closure and pinned requirements. `SOURCE_PARITY.json` verifies byte-preserved copies; `ORIGINAL_FROZEN_SOURCE_PARITY.json` verifies all 26 entries from the original confirmation lock. `preflight.json` independently checks gradients, power derivatives, Gram bounds, zero mixture, bank identity, caps and ledgers in two development cells. `ANALYSIS_LOCK.json` authenticates analysis, auditor and figure sources frozen before the new confirmation outcomes.

## Complete resource accounting

Completed development comprises 1,152 unique banks and 5,760 trajectories. Their saved method CPU totals 2,009.758437 seconds: 13.814809 acquisition and 1,995.943628 continuation. Confirmation comprises 1,920 unique banks and 2,560 trajectories, totaling 620.162203 method CPU seconds: 504.422137 acquisition and 115.740066 continuation. These totals charge a physically shared bank once and each completed trajectory at its final checkpoint, avoiding repeated charges across mixtures or checkpoints.

Method computation includes acquisition, planning and each continuation's setup/training. World construction, post-training evaluation/serialization and research-driver orchestration are separate. The legacy `evaluation_cpu_seconds` field includes score evaluation, row construction and model-NPZ serialization. Its recorded totals are 134.584696 seconds for development and 7.386324 seconds for confirmation: **post-training evaluation/serialization CPU**, not pure scoring CPU.

Development was interrupted and resumed without refitting completed records. The first invocation produced no complete driver wall total. Its completed-context receipts, original checkpoint hashes and resume record are preserved in `interruption_20261208/`. The final driver duration of 380.416326 seconds covers only the resumed segment. Confirmation driver wall time is 347.352810 seconds. Neither is a complete development wall-time claim. Unrecorded interrupted partial work cannot be reconstructed; completed-method CPU excludes that unrecorded work. `COMPLETE_RESOURCE_TOTALS.json` preserves segmented receipts and totals.

The primary assigned cost is `J = tariff + 10 × CPU seconds + 10^-6 × logical bytes`. Raw components and all 15 declared price scenarios are reported separately. The conversion is an experimental accounting choice. In-process logical payloads do not measure a deployed network. Shared candidate acquisition is counted once physically and included in both hypothetical standalone candidate/zero-mixture policy costs.

## Refit a previously frozen episode

Restore a new output state, choose a new raw directory, then run:

```bash
python reproduce_saved.py --materialize-only --output REFIT
python run_joint_ppssl.py confirmation --workers 2 --input-root . --source-root source --output-root REFIT --raw-root RAW_REFIT
```

This evaluates the already exposed 8801–8880 worlds. It is a reproduction episode, not new independent evidence. New fitting clocks measure that episode and must be reported separately. The runner enforces at most two workers and one BLAS thread per worker.

To reproduce development in a new directory:

```bash
python run_joint_ppssl.py freeze-development --input-root . --source-root source --output-root DEV_REFIT --raw-root RAW_DEV_REFIT
python preflight.py --input-root . --source-root source --output-root DEV_REFIT --raw-root RAW_DEV_REFIT
python run_joint_ppssl.py development --workers 2 --input-root . --source-root source --output-root DEV_REFIT --raw-root RAW_DEV_REFIT
python run_joint_ppssl.py select --input-root . --source-root source --output-root DEV_REFIT --raw-root RAW_DEV_REFIT
```

Any newly chosen confirmation requires its own scientific freeze and fresh worlds. Existing confirmation seeds must not be relabeled as unseen data.
