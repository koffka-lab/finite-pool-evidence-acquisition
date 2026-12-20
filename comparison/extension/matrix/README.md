# Paired acquisition for the full matrix

This post hoc experiment reuses the 64 already evaluated worlds in the [first-affordable study](../../certified_run/README.md). No selection or new confirmation sample is implied. The [centered bound](proof.tex) applies to all entries of the fixed moment. The [study section](section.tex) gives the protocol and outcomes. Each policy starts with an empty evidence bank. Caps govern total spending across clients. Only the calibration sublimits are local. Failed requests keep their bills.

## Design

The [upstream protocol](../../certified_run/protocol.json) supplies seeds 731220001–731220064, task definitions, radii, source dictionary, prices, confidence schedule and the previous fixed limits. The grid here uses those tasks, radii 0.05, 0.10 and 0.20, caps 0.10 and 0.25, and five policies. The original radius-dependent random seed is the world seed plus 10,000 times the radius and another 100,000 for the fine task. As before, calibration and sampling use separate keyed generators. Identical client, case, source, epoch and repeat indices have the same potential reports. Only epoch zero runs. Sampling and estimation start after the complete production plan has been selected.

The four calibration policies share [the same planner](matrix.py), [terminal estimator](tight.py), public menu and paid provider. They can spend 20% of each client's nominal share on calibration, with at most 64 audits. Adaptive and EFFECXTIVE use the same optimistic tests on client costs. Adaptive scores the report by mutual information about the task class. EFFECXTIVE uses expected squared posterior displacement over the same task classes, divided by the price. This adapts Algorithm 1 of [Golovin, Krause and Ray, NeurIPS 2010](https://proceedings.neurips.cc/paper_files/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf). It is their computational approximation to equivalence class edge cutting. The experiment takes no approximation guarantee from that paper. For both scores the planner averages over the same smoothed label distribution for a new anchor and uses fixed tie breaking. The paid source and anchors can change with the criterion. Fixed and first-affordable use the original information ranking. Fixed allows 48 audits for radius 0.05 and 64 otherwise. First-affordable checks both terminal candidates at time zero and after each audit.

All calibrated policies compare a plan built from local centered single-source corrections with a global residual gold plan at commitment. The optimistic singleton score can influence calibration only. Each committed weak decoder must cover the entire nonempty surviving support. Gold starts with the global gold plan and buys no audits. All five policies use 0.02 production risk per epoch. The standalone gold control leaves channel risk unused. The study retains the original 0.01 total channel allowance across two epochs and eight clients. The 0.05 guarantee concerns erroneous returns for one trajectory under the stated assumptions. It does not bound the joint failure probability of this whole comparison grid.

## CPU replay

Use CPython 3.12.16 and [the pinned packages](../../requirements.txt) from **this directory**. Choose new output paths. All numerical commands set BLAS and OpenMP thread counts to one.

~~~sh
python -B -m unittest -v test_matrix.py test_tight.py
python -B analyse_matrix.py results/requests.csv.gz replay
cmp results/cells.csv replay/cells.csv
cmp results/contrasts.csv replay/contrasts.csv
python -B display.py replay > replay/tables.tex
python -B -c "from pathlib import Path; assert Path('replay/tables.tex').read_text() in Path('section.tex').read_text()"
~~~

The following commands regenerate paid acquisitions and the separately exposed scalar projection. The scalar extraction uses the 128 coarse adaptive requests at radius 0.10. It reconstructs each client’s sole paid calibration anchor from the original random stream, draws production samples from the remaining cases using the saved plans, and checks the SHA-256 hashes of the entire target and returned matrix before taking the first coordinate. Calibration refreshes cannot change production repeat indices because production excludes the anchor. The bills include every refresh, reconstructed from the stored counts. The original matrix controller uses a global production cap. In the scalar replay, the program checks the full quoted cost of audits plus production against every client’s own cap and the pooled cap before any production draws. All 128 plans pass both checks. No plan is clipped or changed.

~~~sh
python -B run.py fresh --workers 3
cmp results/requests.csv.gz fresh/requests.csv.gz
python -B scalar.py fresh/projection.csv --requests fresh/requests.csv.gz
cmp results/projection.csv fresh/projection.csv
~~~

The [fast path](fast.py) caches indexed potentials in the private simulator for one world. Every request pays independently and increments its own repeat indices. A cached likelihood normalizer depends only on the exact log-mass vector. The uniform posterior and likelihood-ratio support use the same recursion as the original implementation. Only arithmetic and indexed responses are reused. Disable the two fast paths with `--direct` to run against the original provider and confidence updater. The complete first world was checked both ways. The two uncompressed files agreed byte for byte with SHA-256 `f8e074489905dd2024dea37bd4154b5b207429ab673e7de6b6da902c58bc4d8a`.

~~~sh
python -B run.py cached --workers 1 --seed 731220001
python -B run.py direct --workers 1 --seed 731220001 --direct
cmp cached/requests.csv.gz direct/requests.csv.gz
~~~

Different zlib builds can produce different compressed bytes. Compare decompressed CSV if necessary. The tests include enumeration of the concentration terms and conditional ranges on a small finite population, direct verification of the EFFECXTIVE score, repeated purchases, exact likelihood and support comparisons, scoring against the upstream ranking, an integration check for immediate commitment with the global gold candidate, and a direct replay of the sole returned miss through the original paid provider and confidence updater.

## Compact records

- [Requests](results/requests.csv.gz) store costs including failures, production quotes, returned errors, the bias, variance and squared concentration terms, support masks, per-client counts, source choices, hashes of targets, returned moments and paid events. The bound column is the proposed radius even for an unaffordable plan. A blank error or moment hash denotes abstention. A miss compares the realized error with the returned bound with numerical tolerance 1e-10.
- Client fields are space-separated in client order. Four audit source counts per client run from source 0 to 3. Base prices are 1, 4, 12 and 24 versus 40 for gold, multiplied by the stored client gold price divided by 40. Each residual production plan has one source, with -1 for gold. Each mask sets bit h when hypothesis h survived calibration. An event digest covers the client's ordered lists of phase, source, case IDs, new trusted IDs, repeat indices, responses and price. Absent lists are null. The SHA-256 input is compact JSON using comma and colon separators. These digests support deterministic acquisition checks. Individual outcomes require regeneration.
- [Cells](results/cells.csv) include pointwise exact 95% binomial intervals for returns, failed and successful costs separately, resource averages and error summaries. [Contrasts](results/contrasts.csv) use comparator minus adaptive throughout. Positive cost contrasts favor adaptive spending and positive return contrasts favor comparator returns. Relative reductions divide by the comparator's mean cost on the same joint returns.
- The [analysis](analyse_matrix.py) checks the full Cartesian grid, tariff and count identities, client audit caps, aggregate budget, full task-class support compatibility, counts of true-channel exclusions, recorded radius arithmetic, and miss flags. Its 20,000 paired resamples use seed 731220999. Four separate maximum-standardized families cover joint-return costs, all-request costs, joint-return errors and return rates. A missing interval means a bootstrap standard deviation at most 1e-14, fewer than two joint returns, or a resample with no joint returns. A missing contrast means there were no joint returns. The exact paired discordance tests are descriptive and unadjusted.
- [Projection](results/projection.csv) records the full-matrix bill and the first coordinate. The scalar estimate uses the already returned matrix. The maximum client percentage divides each client bill by its own census cost before taking the maximum.
