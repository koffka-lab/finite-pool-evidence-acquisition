# Data and scientific-record provenance

This document maps the public research deposit for **Finite-pool evidence acquisition: attainable costs and paid semantic calibration** to its upstream data, frozen experiments, and earlier records. The repository preserves the completed 8 December 2026 minor revision. A public-access update changes availability documentation; it does not create new experimental replications or replace earlier outcomes.

The upstream attributions and licenses are recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Experimental transformations and their statistical interpretation are specified in the article and technical supplement.

## Upstream recorded datasets

| Dataset | Authoritative source/version | Use and transformation in this study | Preserved record locations |
|---|---|---|---|
| RCAEval RE1 | [Zenodo record 14590730, version v2](https://doi.org/10.5281/zenodo.14590730), by Luan Pham; [RCAEval benchmark](https://github.com/phamquiluan/RCAEval). | Recorded metric-based classification analyses using derived feature views and native benchmark labels. The supplement describes incident grouping, feature construction, split rules, and the distinction from causal root-cause localization. | `inputs/original_recorded_all_arms.csv`, its entry in `inputs/ORIGINAL_NUMERICAL_INPUTS.json`, and the recorded-transfer methods/results in `manuscript/supplement_sections/`. |
| OpenRCA Bank, Market, and Telecom | [Official Microsoft OpenRCA repository](https://github.com/microsoft/OpenRCA) and [ICLR 2025 paper](https://openreview.net/notes/edits/attachment?id=83BGGbxNhX&name=pdf). | Native-label classification, broad and service feature views, grouped incidents, and dataset-adapted score/correction variants. These are derived analyses rather than the benchmark's original agent-localization evaluation. | `inputs/original_openrca_comparisons.csv`, `inputs/original_recorded_all_arms.csv`, their authenticated entries in `inputs/ORIGINAL_NUMERICAL_INPUTS.json`, and the complete recorded-study tables/methods in the supplement. |
| OpenRCA 2.0 | [`anon-ops/ops-lite` revision `581eba39d0bfd2d397eded6cd7cbe3303255521a`](https://huggingface.co/datasets/anon-ops/ops-lite/tree/581eba39d0bfd2d397eded6cd7cbe3303255521a), accessed for the study on 8 December 2026. | Derived broad/service features and native coarse/fine labels for Hotel Reservation, OpenTelemetry Demo, and TrainTicket; authenticated grouped TRAIN/TEST reservation; paid-bank selection and frozen TEST predictions; subsequent recorded direction controls. The later direction/MCDM analyses are explicitly post-evaluation analyses. | `inputs/Original_OpenRCA2_Table_Inputs.zip`, `data/Direction_Controls_Complete.lossless`, manuscript derivation/method descriptions, and the two original archives identified below. |

The upstream original telemetry collections remain available through their providers. The deposit includes the study's derived inputs, saved outcomes, source snapshots, and supporting records described below; it does not claim to mirror every raw upstream telemetry archive. Only the OpenRCA 2.0 revision listed above is asserted here as a Git commit pin. The earlier study's retained numerical-input manifest provides the exact hashes of its preserved summary inputs.

## Synthetic experiments and exact theory checks

| Study | Frozen design and source | Saved evidence and scope |
|---|---|---|
| Exact finite-channel theory | `novelty/theory/frozen_verification_protocol.json`, verification code, and the theorem/proof in `manuscript/`. | All 78 ordered-history optimization checks, exact rational checks, source hashes, and solution summaries under `novelty/theory/results/`. These are checks of the declared mathematical class, not a new recorded dataset. |
| Matched calibration stopping | `novelty/calibration_stopping/` protocols, source freeze, source closure, selection records, and reproduction helper. | Twelve development worlds with 648 executions and 64 confirmation worlds with 768 executions; all paid world traces, failures, six declared cells, uncertainty summaries, and resource decompositions. Frozen seeds generate the synthetic features, latent labels, and channel responses. |
| Earlier certified acquisition | `certified/protocol_frozen.json`, `certified/certified_core.py`, executable source closure, and `certified/source_provenance.json`. | Thirty-two worlds and 3,456 requested decisions. `certified/confirmation_metrics/` contains aggregate-analysis inputs. `data/CERTIFIED_COLUMNS.sci` reconstructs all 38 members of the documented scientific projection, totaling 427,262,504 uncompressed bytes, including every paid query identity, response, repetition, and tariff. |
| Joint PP-SSL reference and independent prediction confirmation | `joint_ppssl/PROTOCOL.md`, development/confirmation configurations, prospectively locked analysis, and preserved scientific sources. | All 63,360 development endpoint scores; 80 confirmation worlds; 2,560 confirmation/ablation endpoints; 3,072 paid-bank receipts; selected coefficients; complete declared resource components. Lossless compact encodings and their manifests are under `joint_ppssl/compact/`. |
| Earlier synthetic and recorded studies | Retained historical source/input manifests and the four original numerical-input records. | `inputs/original_synthetic_policy_results.csv`, `inputs/original_synthetic_all_contrasts.csv`, `inputs/original_recorded_all_arms.csv`, and `inputs/original_openrca_comparisons.csv` preserve the earlier table inputs. Their saved-result replay does not independently regenerate those earlier experiments. |

The synthetic sources are research implementations, not copied production telemetry. The manuscript distinguishes generated worlds from recorded benchmark incidents and distinguishes exact finite-class analysis from the larger controller's empirical behavior.

## Original recorded-data refit archives

The two original archives below supplement the compact table replay. Their frozen identities were already recorded in `ORIGINAL_REFIT_INPUTS.md`; public distribution does not alter their contents. Obtain the matching filenames from the [public kais-2026-12-08 release](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-08), using the direct links in [ORIGINAL_REFIT_INPUTS.md](ORIGINAL_REFIT_INPUTS.md), and verify the SHA-256 before using them.

| Original archive | Bytes | SHA-256 | Role |
|---|---:|---|---|
| `OpenRCA2_Frozen_Evaluation_Reproducibility_20261208.zip` | 95,805,461 | `512045d248ded00132fd01d4d4ea44cfcd5514fb6c23d679c4e66a80edcda67c` | Complete original paid-bank, fold-level cross-validation, teacher/anchor, and finalist records beyond the compact table inputs. |
| `OpenRCA2_Authenticated_Features_and_Reservation_20261208.zip` | 50,525,709 | `d443759b05d8cf4e469bd2ca5181e8ed22b2a85e28e7e96d1f345666ebfce155` | Prepared public-feature arrays and the authenticated original grouped reservation needed for recorded-data refitting. |

The authenticated feature archive contains 922 members (932,752,394 bytes expanded), including all 437 completed case-feature checkpoints, source-member authentication, overlap/grouping metadata, the frozen namespace reservation, prepared numeric arrays, extraction sources, and the original publisher dataset card. Its completed feature manifest identifies the pinned revision above and records that extraction preceded predictor use. The archived 6,435-byte dataset card matches the publisher's pinned `README.md` byte for byte (SHA-256 `342890d4d16b798e88393567d9c468157a0c0bc07a0dc291c715c9dc9c269e04`). The frozen evaluation archive contains 46 outer members; its lossless `fresh_experiment_records.farc` restores 248 original experimental files (792,041,035 bytes), including 36 cross-validation jobs, 36 selected final jobs, paid records, scientific sources, protocols, locks, access receipts, and commit manifests. These contents and both enclosing archive hashes were inspected for the public deposit.

The input archives preserve the original outcomes and provenance. A fresh refit on the same exposed incidents is a reproduction episode; it is not a new independent confirmation sample. The repository's normal saved-result replay does not need to refit models.

## Archival representations and preserved limitations

`data/Direction_Controls_Complete.lossless` restores the complete direction-control package with exact file hashes, including the randomized controls, paid banks, candidate selection records, coefficients, predictions, and minimum-worst selector. `support/scientific_archive_codec.py` performs that restoration. The codec preserves numerical values and requires the original complete-file checksums to match.

`inputs/Original_OpenRCA2_Table_Inputs.zip` is an explicitly compact table-input export. Its final predictions and TEST score records retain original bytes. Its `DERIVATION_MANIFEST.json` documents the compacted validation records, preserved criteria/configurations/costs, and omitted full CV probability matrices. The full original paid-study archive supplies the larger records.

The certified scientific projection preserves all paid scientific observations, aggregate method clocks, and logical payload measurements. It intentionally omits original per-query microtimers and serialized-byte counters; those omitted fields cannot be recovered from `CERTIFIED_COLUMNS.sci`. The repository does not represent that projection as a byte restoration of the original unprojected raw runs. Original aggregate clocks remain authoritative, and newly measured refit clocks must be identified separately.

`PACKAGE_INPUT_HASHES.json`, the prior manifests under `historical/`, the study-specific source/encoding manifests, and the verification receipts identify the relevant byte-level contracts. Historical absolute paths record where an artifact originated; normal replay uses portable repository-relative paths. The complete article, technical supplement, LaTeX source, frozen outcomes, and earlier adverse/null results remain part of the deposit.

