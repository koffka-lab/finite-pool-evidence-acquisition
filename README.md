# Certified Evidence Acquisition with Cost-Aware Semantic Calibration

**Koffka Khan** · The University of the West Indies, St. Augustine · [ORCID](https://orcid.org/0000-0001-7712-1124)

## Current comparison revision · 20 December 2026

[Manuscript](comparison/paper/manuscript.pdf) · [Online Resource 1](comparison/paper/ESM_1.pdf) · [Article sources](comparison/paper/KAIS_manuscript_sources.zip) · [Editable article and supplement](comparison/paper/KAIS_sources.zip) · [Results by baseline](comparison/extension/RESULTS.md) · [Reproduce the CPU studies](comparison/extension/README.md) · [Verification report](publication/KAIS_VERIFICATION_20261220.md)

At radius 0.10 and a quarter-census cap, adaptive stopping cut the average cost of full-matrix certification by **10.41% on coarse tasks and 4.70% on fine tasks** versus fixed limits selected on 16 development worlds and evaluated on 64 fresh worlds. All policies in that comparison served every request. Against inherited limits on the earlier grid, the reductions were 8.58% and 4.84%. The two adaptive rankings tied on coarse cost and their mean fine cost difference was inconclusive. At radius 0.05 and a 10% cap, the first affordable rule served 16 of 64 fine requests versus six for adaptive stopping.

The dictionary pilot led on single-coordinate accuracy. For the incident error rate, difference estimation had the lowest mean absolute error at 25% and 60% and regression at 40%. Paired intervals did not distinguish them from finite-population Cross-PPI. Uncertainty sampling left the fewest incorrect individual decisions at all three caps. The eleven rate estimators and nine decision policies share one pool of 146 incidents.

The [comparison directory](comparison/) contains the current edition. Earlier files below document the original submission and its inputs.

## Archived 9 December 2026 release

Research code, data, complete results and technical supplement accompanying the manuscript prepared for *Knowledge and Information Systems*. This package accompanies the manuscript version of **9 December 2026**.

**Start here:** [Article PDF](manuscript/manuscript.pdf) · [Complete technical supplement PDF](manuscript/supplement.pdf) · [Detailed contents](PUBLICATION_CONTENTS.md) · [Citation](CITATION.cff) · [Submission update](publication/EDITORIAL_UPDATE_20261209.md) · [Earlier revision report](REVISION_REPORT.md)

Repository: <https://github.com/koffka-lab/finite-pool-evidence-acquisition>. The designated archival version is `kais-2026-12-09`; its [release page](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-09) is the download location for the complete research package and the two larger original refit-input archives. The release provides the versioned download assets.

The manuscript develops an exact finite-channel tariff–error frontier attained by a mixture of legal protocols, and a specified pairwise count relaxation whose gap is unbounded with confidence and source noise fixed. A separate matched experiment evaluates adaptive calibration stopping against development-selected fixed budgets while holding the semantic model, audit ranking, production library and certificate fixed. The finite-class theorem characterizes attainable cost, while the matched controller comparison measures calibration savings.

## Working from GitHub

This repository and its releases are the working source for the paper. Retrieve files here, use a temporary checkout for analysis or experiments, and commit completed source changes or publish larger result archives with checksums. The owner requested this workflow on 9 December 2026 to avoid duplicate production files in ChatGPT storage; `AGENTS.md` records the instructions for subsequent work.

The [current cover letter](submission/Cover_Letter.pdf) presents the paper's novelty, contributions and relevance to KAIS. Its [editable source](submission/cover_letter_source/) is included. Historical saved versions are preserved in the [saved-file archive](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/saved-files-2026-12-09), indexed by the [preservation manifest](preservation/KAIS_Saved_File_Archive_20261209_Manifest.json).

## Journal submission files

The [submission guide](submission/SUBMISSION_GUIDE.md) identifies the flat manuscript upload ZIP, separate cover letter and portal metadata. The [9 December editorial update](publication/EDITORIAL_UPDATE_20261209.md) records the title, professional wording revision and document checks.

## Quick start: reproduce the saved results

Use an ordinary writable checkout or extracted research package. The recorded environment used **Python 3.12.16** and the versions pinned in [requirements.txt](requirements.txt). From the repository root:

```bash
python -m pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python reproduce_novelty.py --output replay/novelty
```

Choose a **new empty output directory** each time. The command reanalyzes all 64 saved calibration-confirmation worlds, recomputes their uncertainty and resource summaries, and runs all 78 finite ordered-history optimization checks in a separate output copy. It verifies the frozen calibration source closure and compares the scientific confirmation summaries with the saved results. It acquires no new data and fits no models. Results and `REPLAY_RECEIPT.json` are written under `replay/novelty/`; the completed experimental records remain unchanged.

For the earlier certified, prediction and recorded-data studies, run:

```bash
python reproduce_tables.py --output replay/earlier
```

This verifies [PACKAGE_INPUT_HASHES.json](PACKAGE_INPUT_HASHES.json), restores compact records as needed, and recomputes the earlier tables and figures. To select branches, use `--only original`, `--only certified`, `--only joint` or `--only directions`; several names may follow one `--only`. Both root replay commands accept outputs under `replay/`, under `verification/`, or outside the repository. An existing nonempty output is rejected.

Normal saved-result replay needs no historical workspace or network access after dependencies are installed. Allow approximately 1 GB of temporary space for the earlier compact-record replay and optional trace inspection. Set `TMPDIR` to a writable location if needed. The [portability receipt](verification/novelty_portability_audit.json) records the completed replay check: scientific confirmation and theory results agree, while timestamps and newly measured computation times can differ. Reanalysis does not constitute another experimental replication.

## Where to find the material

| Location | Contents |
| --- | --- |
| [manuscript/](manuscript/) | Article, **complete technical supplement**, active LaTeX source, bibliography and document dependencies. Start with `manuscript.tex` or `supplement.tex`. |
| [novelty/theory/](novelty/theory/) | Exact finite-channel result, frozen verification protocol, verifier and all 78 mathematical-check records. |
| [novelty/calibration_stopping/](novelty/calibration_stopping/) | Matched stopping experiment: development candidates, frozen protocol, confirmation paid records, replay helpers and complete reports. |
| [certified/](certified/) | Earlier 32-world certified-acquisition experiment, executable source closure, saved metrics and certificate audits. |
| [joint_ppssl/](joint_ppssl/) | Independent 80-world prediction study, development selection, coefficients, paid observations and resource records. |
| [data/](data/) and [inputs/](inputs/) | Compact scientific traces, exact-restoration direction controls, original saved predictions and authenticated numerical inputs. |
| [saved_diagnostics/](saved_diagnostics/) | Analyses of the saved original predictions, selection margins, preferences and resources. |
| [published_tables/](published_tables/) and [figures/](figures/) | Saved display tables and figures used in the documents. |
| [support/](support/) | Compact-record restoration and scientific-audit utilities. |
| [verification/](verification/) and [minor_revision/](minor_revision/) | Replay receipts, preservation checks, document audits and the completed minor-revision response. |
| [historical/](historical/) | Earlier manifests, documentation and provenance retained for traceability. |

[PUBLICATION_CONTENTS.md](PUBLICATION_CONTENTS.md) gives a fuller inventory and maps the results to their replay commands. The full supplement includes the proofs, experimental protocols, complete outcome tables, recorded-direction/native-control/MCDM studies and resource details; the complete evaluated conditions are included.

## Frozen study scope

| Study | Included scope | Interpretation |
| --- | --- | --- |
| Exact finite-channel frontier | 60 frontier checks, 12 fixed-confidence checks and 6 illustrative checks; all 78 full-history optimization solutions are saved. | Verification of the stated finite class and formulas. |
| Matched calibration stopping | 12 development worlds and 648 executions; 8 fixed-budget candidates; 64 new confirmation worlds and 768 executions across coarse/fine tasks and radii 0.05, 0.10 and 0.20. | Same-interface comparison of the implemented adaptive rule with development-selected fixed budgets, first epoch only. |
| Earlier certified acquisition | 32 frozen worlds, two epochs and 3,456 requested decisions. | Expenditure to a requested moment radius for the unchanged finite target, under the declared channel and sampling assumptions. |
| Joint-reference prediction | Full declared development grid and an independent 80-world confirmation; all eight evaluated conditions. | Paired prediction loss and assigned-resource comparisons across eight conditions in each world. |
| Recorded-data and original saved analyses | Original predictions, TEST scores, authenticated compact validation inputs, matched directions, native controls, MCDM and minimum-worst analyses. | Frozen recorded-data prediction studies and subsequent post-evaluation mechanism analyses. |

At radii 0.10 and 0.20, both calibration policies return certificates in every confirmation world, and their production selections and tariffs match in every paired world. The relative acquisition-tariff reductions from calibration are 0.92% coarse and 1.45% fine at 0.10, and 8.09% and 3.76% at 0.20. At radius 0.05, adaptive versus fixed return counts are 24 versus 16 for coarse tasks and 3 versus 9 for fine tasks; the fixed policy is also cheaper in the three jointly successful fine worlds. Complete results, including failures, are in the [calibration report](novelty/calibration_stopping/report/RESULTS.md).

Actual paid tariff, process CPU, elapsed time and payload are reported separately. A development failure penalty is a selection score, not expenditure. Cost contrasts among jointly successful worlds are explicitly conditional; a cheap failed request is not a saving. The return guarantee bounds erroneous returns under the stated assumptions, and does not guarantee a return probability or conditional coverage among successful requests. The supplement specifies the two separate approximate bootstrap cost families and the sparse-cell rule.

## Build the article and complete supplement

The ready-to-read PDFs are [manuscript/manuscript.pdf](manuscript/manuscript.pdf) and [manuscript/supplement.pdf](manuscript/supplement.pdf). To rebuild from the repository root:

```bash
python novelty/build_documents.py
```

The script uses **latexmk/pdfLaTeX** when available, with **Tectonic** as a fallback. It builds the article and supplement twice each to resolve their cross-document references and writes build logs under `novelty/build_logs/`. A first TeX installation may need to obtain standard packages. Rebuilding changes generated PDFs, intermediate files and build receipts, so use a separate working copy to preserve the archived manifest.

`novelty/plot_exact_frontier.py` draws the figure from the proved formulas. `novelty/build_prediction_summary.py` and `novelty/build_resource_appendix.py` regenerate derived displays. These presentation scripts overwrite their derived files and are not required for normal saved-result replay. Packaging and relocation scripts preserve preparation history; they are not replay entry points.

## Repeat acquisitions or refit models

To repeat the already evaluated 64-world calibration acquisition experiment in a separate copy, choose an output path that **does not yet exist**:

```bash
python novelty/calibration_stopping/reproduce_confirmation.py --output ../fresh_calibration_execution --workers 2
```

This performs simulated paid acquisitions using the frozen seeds and selected settings, records new timings, and audits the regenerated ledgers. It is a reproduction of the evaluated experiment, not a new independent confirmation sample. The completed acquisition experiment is already supplied; the full-generation helper was not redundantly rerun for delivery. Do not run development or freeze commands over the completed records. The [calibration README](novelty/calibration_stopping/README.md), [certified README](certified/README_CERTIFIED.md) and [joint-study README](joint_ppssl/README.md) document their respective execution and audit workflows.

Full recorded-data model refitting additionally requires two preserved original archives. Their designated release-download links are:

- [OpenRCA2_Frozen_Evaluation_Reproducibility_20261208.zip](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/download/kais-2026-12-09/OpenRCA2_Frozen_Evaluation_Reproducibility_20261208.zip)
- [OpenRCA2_Authenticated_Features_and_Reservation_20261208.zip](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/download/kais-2026-12-09/OpenRCA2_Authenticated_Features_and_Reservation_20261208.zip)

[ORIGINAL_REFIT_INPUTS.md](ORIGINAL_REFIT_INPUTS.md) records their exact sizes and SHA-256 identities. These larger archives are not needed for ordinary saved-result replay. A refit on already evaluated incidents remains a reproduction. Consult the [release page](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-09) for uploaded assets.

## Preservation and provenance

The completed minor revision clarifies the relaxation, implemented stopping rule, related-work boundary, bootstrap, cohort variability and CPU interpretation. It does not change frozen experimental sources, data or numerical outcomes. The [revision report](REVISION_REPORT.md), [response](minor_revision/RESPONSE_TO_MINOR_REVIEW.md) and [frozen-science audit](minor_revision/frozen_science_audit.json) document that scope.

`data/CERTIFIED_COLUMNS.sci` retains the documented scientific projection, including all 32 world traces and paid responses. Original per-query microtimers and serialized-byte counters are omitted; aggregate clocks and logical payload remain. `data/Direction_Controls_Complete.lossless` restores the recorded-direction package with exact file hashes. The original table-input ZIP preserves final predictions and TEST scores exactly, plus a documented compact derivation of validation inputs; it does not restore every original CV probability matrix. [Historical documentation](historical/README.md) gives the optional restoration and audit commands.

[PACKAGE_INPUT_HASHES.json](PACKAGE_INPUT_HASHES.json) authenticates the delivery files listed in it. Earlier manifests and changed-document versions remain under `historical/`, including `historical/novelty_revision_20261208/`. Historical absolute paths identify origin; they are not runtime dependencies. The calibration paid-record audit covers all 1,416 development and confirmation executions, with receipt-only replays of 18 development decisions and all 12 decisions in the first confirmation world. Audits establish computational consistency of the supplied evidence, not additional replications or claims beyond the manuscript. No script submits the work to a journal.
