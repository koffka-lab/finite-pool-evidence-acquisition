# Research-package contents and reproduction map

This inventory accompanies **Finite-pool evidence acquisition: attainable costs and paid semantic calibration**, by **Koffka Khan**. It describes the completed revision dated 8 December 2026 and the designated repository version `kais-2026-12-08` at <https://github.com/koffka-lab/finite-pool-evidence-acquisition>. Journal publication status is not asserted by this deposit.

Use the [README](README.md) for installation and the short replay workflow. The [versioned release page](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-08) is the designated download location for the complete research package and larger original refit inputs; availability is determined by its uploaded assets.

## 1. Article and complete technical supplement

| Item | Location |
| --- | --- |
| Article PDF | [manuscript/manuscript.pdf](manuscript/manuscript.pdf) |
| **Complete technical supplement PDF** | [manuscript/supplement.pdf](manuscript/supplement.pdf) |
| Active article source | [manuscript/manuscript.tex](manuscript/manuscript.tex) |
| Active supplement source | [manuscript/supplement.tex](manuscript/supplement.tex) |
| Included section sources and bibliography | [manuscript/](manuscript/), including [supplement_sections/](manuscript/supplement_sections/) |
| Document-build entry point | [novelty/build_documents.py](novelty/build_documents.py) |
| Completed revision explanation | [REVISION_REPORT.md](REVISION_REPORT.md) and [minor_revision/RESPONSE_TO_MINOR_REVIEW.md](minor_revision/RESPONSE_TO_MINOR_REVIEW.md) |
| Package citation metadata | [CITATION.cff](CITATION.cff) |

The supplement contains the full proofs, certificate and sampling details, implemented-method specifications, prospective configurations, complete declared outcomes, uncertainty methods and resource accounting. It also retains the earlier prediction extension and the complete recorded-direction, native-control, MCDM and minimum-worst analyses, with their exploratory status and adverse outcomes. It is part of the research contribution, not a shortened appendix.

The active document roots are the two `.tex` files above. Historical manuscript fragments, reports and draft hashes elsewhere document the development history; they are not alternative current document entry points. Running `python novelty/build_documents.py` from the repository root rebuilds both PDFs with Tectonic, or with latexmk/pdfLaTeX if Tectonic is unavailable. Use a working copy when rebuilding so the delivered files and their manifest remain intact.

## 2. Exact finite-channel result

[novelty/theory/README.md](novelty/theory/README.md) explains the mathematical class, attainable frontier and limits of the claim. The executable verifier and all declared checks are retained.

| Material | Location |
| --- | --- |
| Frozen verification cases and tolerances | [frozen_verification_protocol.json](novelty/theory/frozen_verification_protocol.json) |
| Exact rational checks and ordered-history optimization | [verify_constructive_policy.py](novelty/theory/verify_constructive_policy.py) |
| Verification summary | [verification_summary.json](novelty/theory/results/verification_summary.json) |
| All 60 frontier checks | [frontier_lp_checks.csv](novelty/theory/results/frontier_lp_checks.csv) |
| All 12 fixed-confidence separation checks | [fixed_confidence_separation.csv](novelty/theory/results/fixed_confidence_separation.csv) |
| Six illustrative tariff cases | [illustrative_frontier.csv](novelty/theory/results/illustrative_frontier.csv) |
| Return-versus-abstention contract | [abstention_contract.md](novelty/theory/abstention_contract.md) |

The theorem applies to its stated finite-channel class and permits the declared adaptive policies. Its exact optimum does not confer global optimality on the larger empirical controller. The 78 numerical solutions check the theorem on the frozen cases; they are not independent empirical datasets.

For a replay that preserves the delivered theory outputs, use the root command `PYTHONDONTWRITEBYTECODE=1 python reproduce_novelty.py --output replay/novelty`. It copies the verifier and protocol into the fresh output before execution. Running the theory script directly would instead write to its own results directory.

## 3. Matched calibration-stopping experiment

[novelty/calibration_stopping/README.md](novelty/calibration_stopping/README.md) describes the complete design. The two arms share the semantic dictionary, task-equivalence audit ranking, prices, production library, certificate and gold fallback. The comparison changes the stopping rule, using development-selected fixed budgets that include zero as a candidate. Both arms freeze production plans before production outcomes are observed.

| Material | Location |
| --- | --- |
| Experiment driver and analysis | [study.py](novelty/calibration_stopping/study.py) |
| Matched fixed-budget implementation | [fixed_budget.py](novelty/calibration_stopping/fixed_budget.py) |
| Prospective configuration, selected settings and source hashes | [protocol_frozen.json](novelty/calibration_stopping/protocol_frozen.json) |
| Separate confirmation authorization | [execution_authorization.json](novelty/calibration_stopping/execution_authorization.json) |
| Development outcomes and paid records | [development/](novelty/calibration_stopping/development/) |
| Confirmation outcomes and paid records | [confirmation/](novelty/calibration_stopping/confirmation/) |
| Complete numerical report | [report/RESULTS.md](novelty/calibration_stopping/report/RESULTS.md) |
| All development candidates | [all_development_candidates.csv](novelty/calibration_stopping/report/all_development_candidates.csv) |
| All six confirmation cells | [confirmation_outcomes.csv](novelty/calibration_stopping/report/confirmation_outcomes.csv) |
| Component resources and mechanism decomposition | [report/](novelty/calibration_stopping/report/) |
| Saved-result replay | [reproduce_saved.py](novelty/calibration_stopping/reproduce_saved.py) |
| Separate-copy acquisition regeneration | [reproduce_confirmation.py](novelty/calibration_stopping/reproduce_confirmation.py) |
| Paid-record audit | [verify_saved.py](novelty/calibration_stopping/verify_saved.py) |

The development sample contains 12 worlds and 648 executions. Confirmation contains 64 new worlds and 768 executions: two policies, two task resolutions and three radii, first epoch only. Every declared condition, failure and unfavorable comparison remains in the package. The report distinguishes actual tariff from the development failure penalty, and conditional jointly successful cost contrasts from all-world paid cost. CPU, elapsed time and logical payload are separate quantities.

From the repository root, the combined saved replay is:

```bash
PYTHONDONTWRITEBYTECODE=1 python reproduce_novelty.py --output replay/novelty
```

To replay only calibration summaries, also from the root:

```bash
PYTHONDONTWRITEBYTECODE=1 python novelty/calibration_stopping/reproduce_saved.py --output replay/calibration_only
```

For the combined root command, use a new empty output directory. For the calibration-only helper, choose an output path that does not yet exist. The saved helper recomputes six-cell outcomes, paired bootstrap summaries, exact binomial uncertainty and resources, checks the frozen source closure, and compares the scientific results with the saved summary. It does not acquire evidence or overwrite completed confirmation records.

To regenerate the evaluated acquisitions and audit their ledgers:

```bash
python novelty/calibration_stopping/reproduce_confirmation.py --output ../fresh_calibration_execution --workers 2
```

The output path must not yet exist. This creates a separate execution root and repeats the frozen seeds; it is not an independent confirmation sample. Do not rerun development or freeze over the completed study. The supplied helper was not redundantly executed for delivery, and new clocks must not silently replace the original measurements.

## 4. Earlier experiments, data and complete supporting results

| Material | Included contents and access |
| --- | --- |
| [certified/](certified/) | Earlier 32-world certified-acquisition study, frozen source closure, protocols, confirmation metrics, planned and returned certificates, failure outcomes and resources. See [README_CERTIFIED.md](certified/README_CERTIFIED.md). |
| [data/CERTIFIED_COLUMNS.sci](data/CERTIFIED_COLUMNS.sci) | Documented scientific trace projection for all 32 worlds, retaining paid query identities/responses/repetitions/tariffs, plans, moments, certificates and aggregate measurements. Original per-event microtimers and serialized-byte counters are not included. |
| [joint_ppssl/](joint_ppssl/) | Full joint-reference development selection and independent 80-world confirmation, saved coefficients, paid observations, same-bank controls and component resources. See [README.md](joint_ppssl/README.md) and [PROTOCOL.md](joint_ppssl/PROTOCOL.md). |
| [data/Direction_Controls_Complete.lossless](data/Direction_Controls_Complete.lossless) | Exact-restoration archive of the full matched-direction package, including randomized menus, paid-bank jobs, realized rotations, validation, selected coefficients, predictions, displacement checks and minimum-worst outcomes. |
| [inputs/Original_OpenRCA2_Table_Inputs.zip](inputs/Original_OpenRCA2_Table_Inputs.zip) | Original final predictions and TEST scores, plus documented compact validation inputs for replay; not every original CV probability matrix. |
| [inputs/ORIGINAL_NUMERICAL_INPUTS.json](inputs/ORIGINAL_NUMERICAL_INPUTS.json) | Authenticated original synthetic and recorded summary-table inputs. Their replay does not independently repeat the earlier training. |
| [saved_diagnostics/](saved_diagnostics/) | Original radius, selection, preference and resource analyses based on saved predictions. |
| [published_tables/](published_tables/) and [figures/](figures/) | Complete retained display material used by the article and supplement. |

Run `python reproduce_tables.py --output replay/earlier` from the root to replay these saved analyses, or select branches with `--only original certified joint directions`. The command verifies the package manifest and restores compact direction records to temporary storage. Full scientific trace expansion is optional for aggregate table replay. [historical/README.md](historical/README.md) records the optional trace-restoration and moment-audit commands, including the distinction between the certified scientific projection and the exact-restoration direction archive.

The recorded-direction, native-control, MCDM and selector analyses were developed after exposure of the original TEST evaluation. Paid TRAIN selection and prediction locks are retained, but these analyses remain post-evaluation mechanism studies. They do not become fresh confirmation through replay or refitting. The independent prediction study retains all eight conditions and reports acquisition tariff separately from computation and payload tradeoffs.

## 5. Larger original refit inputs

Ordinary saved-result replay is self-contained. Full recorded-data refitting additionally needs these original preserved archives, designated as assets of the [versioned release](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-08):

- [OpenRCA2_Frozen_Evaluation_Reproducibility_20261208.zip](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/download/kais-2026-12-08/OpenRCA2_Frozen_Evaluation_Reproducibility_20261208.zip): full paid-bank, fold-level CV, teacher/anchor and original finalist records beyond the compact table inputs.
- [OpenRCA2_Authenticated_Features_and_Reservation_20261208.zip](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/download/kais-2026-12-08/OpenRCA2_Authenticated_Features_and_Reservation_20261208.zip): prepared public-feature arrays and authenticated original reservation.

[ORIGINAL_REFIT_INPUTS.md](ORIGINAL_REFIT_INPUTS.md) records their exact byte sizes and SHA-256 identities. The restored direction-control README supplies explicit-path preparation and refitting commands. Preserve the completed locks and prepare a separate copy for a refit. The original evaluation incidents do not become independent confirmation data when rerun.

## 6. Integrity, history and reproducibility boundaries

[PACKAGE_INPUT_HASHES.json](PACKAGE_INPUT_HASHES.json) authenticates the files it lists. [verification/](verification/) contains computational replay, restoration, source-preservation and document-build receipts. [minor_revision/](minor_revision/) contains the response, clarification audits and frozen-science comparison against the preceding package. The minor revision changed explanations and formal specification, without rerunning experiments, tuning policies or modifying the protected numerical results.

[historical/](historical/) preserves earlier documentation and manifests, including the prior novelty-revision versions. Historical absolute filesystem paths are provenance, not required runtime locations. Archive format and preservation scope are documented explicitly; scientific equivalence should not be confused with byte restoration where original per-query instrumentation was omitted.

Saved replay, optional paid-record audit, same-seed acquisition regeneration and fresh model refitting answer different reproducibility questions. None adds a new independent evaluation cohort by itself. The supplement states the finite-channel assumptions, return-versus-abstention guarantee, conditional comparisons and approximate uncertainty scope needed to interpret the results. The supplied scripts perform no journal submission.
