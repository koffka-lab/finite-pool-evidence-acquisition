# Finite-pool evidence acquisition: completed novelty revision

This package accompanies **Finite-pool evidence acquisition: attainable costs and paid semantic calibration**, revised on 8 December 2026 for Knowledge and Information Systems. The final article is 31 pages and the technical supplement is 78 pages. Their PDFs and complete active LaTeX sources are in `manuscript/`. `REVISION_REPORT.md` explains the changes, measured gains and limits.

The new contribution has two distinct parts. An exact finite-channel cost frontier is attained by a mixture of legal protocols. In a specified subfamily, the pairwise count relaxation has an unbounded gap with confidence and source noise fixed. Separately, a matched experiment evaluates calibration stopping while preserving the production planner and information contract. It does not establish optimality of the larger controller.

## Reproduce the new analyses

Use Python 3.12.16 and the pinned versions in `requirements.txt`. Extract the package into an ordinary writable directory and run from its root:

```bash
PYTHONDONTWRITEBYTECODE=1 python reproduce_novelty.py --output replay/novelty
```

Choose a new empty output directory. This command reanalyzes all 64 saved confirmation worlds, recomputes the uncertainty summaries and runs all 78 finite ordered-history optimization checks. It acquires no data and fits no models. It checks the frozen calibration source closure and compares every scientific confirmation summary with the original result. Theory calculations run in a separate copy so the locked outputs remain untouched. A receipt identifies every replay output.

The delivered command was executed successfully from this portable package. Every scientific field in the confirmation and theory results agrees; analysis timestamps and measured computation times may change. The receipt is `verification/novelty_portability_audit.json`.

To repeat the entire already evaluated 64-world acquisition experiment in a separate new copy, run:

```bash
python novelty/calibration_stopping/reproduce_confirmation.py --output ../fresh_calibration_execution --workers 2
```

That command performs simulated paid acquisitions using the frozen seeds and selection, and records new execution times. It is a reproduction of the evaluated experiment, not an independent confirmation sample. The original acquisition experiment was already executed in full. The full-generation helper is supplied; it was not redundantly rerun for delivery.

## New theory and experiments

`novelty/theory/` contains the analytic model description, complete frozen mathematical protocol, verification implementation and all 78 solution records. The proof and theorem are in the article and supplement. Exact rational checks validate partial-response posterior risks, worldwise parity errors and the declared pairwise constraints. The maximum original optimization discrepancy is 3.553e-15.

`novelty/calibration_stopping/` contains 12 development worlds (648 executions), all eight fixed-budget candidates, the selected budgets, the prospective protocol/source freeze and 64 confirmation worlds (768 executions). Complete paid records and outcome summaries are retained for every world. `report/` contains the complete six-cell table, every development candidate, component resources, mechanism decomposition and delivery audit. Every failure and unfavorable condition remains visible.

At radii 0.10 and 0.20 both policies return certificates in every confirmation world. Production choices and tariffs are identical in every paired world, so all acquisition savings arise from calibration. At 0.10 the relative tariff reductions are 0.92% coarse and 1.45% fine; at 0.20 they are 8.09% and 3.76%. At 0.05 the return counts are 24 versus 16 coarse and 3 versus 9 fine (adaptive versus fixed). The fixed policy is also cheaper on the three jointly successful fine worlds. Cheap failed requests are not reported as savings.

The return guarantee bounds erroneous returns under the declared finite-channel and sampling assumptions. It does not ensure a particular return rate, conditional coverage among successful requests, or global acquisition optimality. The observed 564 returns with no violations do not prove certain coverage. The exact finite-policy theorem and the empirical stopping comparison establish different statements.

## Build the documents

From the package root:

```bash
python novelty/build_documents.py
```

This uses Tectonic if available, otherwise a working `latexmk`/pdfLaTeX installation. It builds the article and supplement twice each to resolve cross-document references. A first installation may need to obtain standard TeX packages. The delivered PDFs were built with Tectonic, with no unresolved or duplicate cross-references, missing characters or overfull boxes in the final logs. The editable source archive includes the same document dependencies and a standalone build script.

The figure follows the proved formulas and is generated by `novelty/plot_exact_frontier.py`. The unchanged prediction extension's compact table and full component resources are generated by `novelty/build_prediction_summary.py` and `novelty/build_resource_appendix.py`. These presentation scripts overwrite only their derived displays; run them in a working copy if preserving delivery hashes. Packaging/relocation scripts document this revision's preparation and are not needed for scientific replay.

## Earlier studies remain available

The prior studies are retained unchanged. Their portable saved-result entry point is:

```bash
python reproduce_tables.py --output replay/earlier
```

It accepts `--only original`, `--only certified`, `--only joint` and `--only directions`. It verifies `PACKAGE_INPUT_HASHES.json`, restores compact records as needed and recomputes the earlier analyses. Normal replay needs no historical workspace and no network access once dependencies are installed. About 1 GB of temporary space accommodates the compact replay and optional trace inspection. This command does not independently repeat prior training or acquisitions.

`certified/` contains the earlier 32-world certified-acquisition study and its executable source closure. `data/CERTIFIED_COLUMNS.sci` preserves the documented scientific trace projection, including all 32 world traces and paid responses. The original per-query microtimers and serialized-byte counters are not in that projection; aggregate clocks and logical payload remain. `joint_ppssl/` preserves the independent 80-world joint-reference prediction study, development grid, coefficients, paid observations and complete component resources. `data/Direction_Controls_Complete.lossless` restores the full recorded-data matched-direction package with exact hashes. `inputs/Original_OpenRCA2_Table_Inputs.zip` preserves the original predictions and TEST scores, plus documented compact validation inputs.

`historical/README.md` gives full optional restoration and audit commands for those formats. `ORIGINAL_REFIT_INPUTS.md` identifies the separate larger original archives needed for fresh recorded-data refits. Those archives are not needed for the article's saved-result tables. The original source and input manifest is retained as `historical/PACKAGE_INPUT_HASHES.json`.

The complete recorded-direction, native-control, MCDM and minimum-worst analyses are in the supplement. Their post-evaluation status is retained. Moving the whole exploratory branch did not remove unfavorable rows from a retained study. The independent prediction extension displays all eight conditions; its supplement distinguishes lower acquisition tariff from higher computation and its payload tradeoffs.

## Integrity and scope

`PACKAGE_INPUT_HASHES.json` authenticates the delivered files except itself. `verification/novelty_prior_preservation.json` checks every file in the earlier input manifest: only the root README, response report and completion status changed, and their original versions are archived. No earlier scientific source, input or result was changed. Historical absolute paths in receipts record provenance rather than runtime dependencies.

The new paid-record audit covers all 1,416 development and confirmation executions. Receipt-only replays cover 18 development decisions and all 12 decisions in the first confirmation world. The sources, protocol, output summaries and audits are included. Reanalysis demonstrates computational reproducibility of these inputs; it does not add experimental replications or establish broader practical benefit. No journal submission is performed by these scripts.
