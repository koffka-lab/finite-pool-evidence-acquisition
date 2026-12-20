# Reproducing the revised comparison

[Main article](../paper/manuscript.pdf) · [Supplement](../paper/supplement.pdf) · [Editable sources](../paper/KAIS_sources.zip) · [Results by baseline](RESULTS.md) · [Literature and adaptation notes](../literature/SOURCES.md)

The primary comparison asks how much each policy pays to return a bound on an entire matrix. When service differs, compare the number of requests served and the cost of failed attempts as well as the bill on common returns. The scalar and incident experiments answer different questions. Their error minima cannot identify the cheapest method with a full-matrix guarantee.

## Where the evidence is

| Question | CPU runs and records | Interpretation |
|---|---|---|
| Would stronger trusted sampling change the earlier result? | [Historical comparison](history/README.md), 4,608 decisions over 160 existing worlds | Applying a sharper bound only to the trusted alternative reverses the cost ordering in five of six radius 0.10 cells. |
| Does stopping matter with the same bound for every rule? | [Matrix](matrix/README.md), [proof](matrix/proof.tex), [3,840 requests](matrix/results/requests.csv.gz) | Five policies, two caps, two resolutions, three radii and 64 paired worlds. Changing the ranking to EffECXtive isolates selection from stopping. |
| Does the comparison change after fitting the limits again? | [Retuning](retune/README.md), 288 development and 384 test requests | Select once per resolution on 16 development worlds. Compare on 64 fresh worlds with separate inference conditional on the limits. |
| Do the conclusions hold for a single coordinate? | [Scalar](scalar/README.md), 1,280 policy outcomes plus [128 projections](matrix/results/projection.csv) from the matrix run | Check the pooled and per-client constraints separately. Paired contrasts compare the centered rule with eight point alternatives at two caps. |
| Do the conclusions transfer to held-out records? | [Optical digits](real/README.md), 3,456 requests over 54 cells | The one evaluation split contains 1,280 images. Training, pilot and evaluation rows are disjoint. The supplied channel model and the learned model have different validity conditions. |
| Which rule estimates the error rate or finds individual errors? | [Estimation](incidents/est/README.md) with [survey controls](incidents/simple/README.md) has 25,344 requests and 152,064 follow-up checks. [Classification](incidents/label/README.md) has 20,736 requests and 124,416 checks. | Each uses 64 orders, 12 versions of 146 archived cases and three budgets. Eleven estimators and nine classification policies have separate contrasts. The 4,096-order sensitivity is a separate two-method check. |
| What can be proved about optimal cost? | [Exact frontier and tests](../refinement/README.md) and [main text](../paper/finite_pool_query_complexity.tex) | The separation theorem concerns the masked finite problem. The empirical controller searches a restricted plan library. Secondary prediction and preference studies appear in the supplement. |

This is a follow-up analysis after examining the earlier results. Multiple tasks, budgets, orders and looks reuse observations. They are dependent. Bootstrap intervals apply to the stated contrast families, conditional on the populations and simulated tariffs. They cannot certify a new population. File hashes verify the recorded bytes. Separate acquisition and replay commands test how the records were obtained.

## Verify from a checkout

Start at the repository root on the comparison branch with original line endings and a new output directory for each command. The first check needs only the Python standard library. For numerical reproduction use CPython 3.12.16 and [these versions](../requirements.txt). The replay driver disables CUDA and limits numerical libraries to one thread per worker.

~~~sh
python -B comparison/check.py
python -m pip install -r comparison/requirements.txt
python -B comparison/reproduce.py --replay-ledgers
python -B comparison/extension/replay.py ../replayed
python -B comparison/extension/results.py | diff - comparison/extension/RESULTS.md
python -B publication/verify_comparison.py
~~~

The first command checks the comparison manifest, decompresses the 110 earlier event files and validates the new inventories and totals. The second numerical workflow in the extension prints a MATCH for each of history, matrix, retune, real, scalar, est and label. It recomputes the gold designs, audits saved purchases, regenerates numeric summaries, recomputes the paired intervals and follow-up schedules, and compares deterministic outputs with the committed files. Tests also repeat selected purchases without cached fits. The scorecard checks all 60 incident means in the article. The older comparison replay includes 39 tests. The extension includes another 40.

## Repeat purchases from the beginning

~~~sh
python -B comparison/extension/replay.py ../fresh --fresh --workers 3
~~~

This also runs all first-stage acquisitions for the extension and compares the deterministic records. To repeat a subset, append, for example, '--panels est label'. Each panel README gives the individual commands. Wall clocks can change with host load. The separate [earlier comparison](../README.md#reproduction) and [9 December release](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-09) retain their original procedures. Historical inputs and earlier published outcomes are not overwritten by these commands.

## Build both documents

~~~sh
python -B comparison/paper/build.py ../article
~~~

Use pdfLaTeX, BibTeX and the packages in the supplied preamble. The builder resolves cross-document references from clean sources, creates a flat ZIP, then independently compiles both roots from that ZIP, with fresh auxiliary files. [Build report](../paper/build_report.json) lists page counts, reference counts, warnings tested and PDF hashes. Different TeX installations can change PDF bytes and layout. After editing either document, use the modular sources and rebuild to refresh companion numbers.
