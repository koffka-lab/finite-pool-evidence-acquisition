# Incident-level labeling on 64 new acquisition draws

We applied the nine labeling rules to the 146 OpenRCA2 incidents in the [recorded study](../../../recorded/README.md). The 64 new seeds run from 881220001 to 881220064 inclusive. These are the same seeds as in the [error-rate experiment](../est/README.md). Each seed fixes the common random pilot of 15 incidents and the acquisition randomization used across two task resolutions, two feature views, three historical training banks and three incremental caps. The source data, fitted predictors, prices and procedures remain fixed. This is an exploratory comparison on previously evaluated incidents. More acquisition draws improve the precision of the conditional comparisons. They provide no additional incident populations.

## Main findings

Uncertainty sampling left 15.71%, 10.31% and 4.75% of decisions incorrect at the three increasing caps. Its nearest competitors were the proxy-only fit at 25% and local margin ranking at 40% and 60%. Their excess error was 1.24, 1.36 and 2.19 percentage points with respective simultaneous 95% intervals of [0.65, 1.84], [0.92, 1.80] and [1.81, 2.57]. At 40% both uncertainty and local margin ranking bought 58 labels. The latter had lower mean absolute error for prevalence (5.48 versus 9.21 points) and returned more five-look certificates at radius 0.10 (313 versus 102 out of 768).

The five-look audit returned 19,259 certificates with 19 misses. The fixed final look returned 22,599 with 41 misses. Mean costs including failed requests were 4,142.39 and 4,356.59 units, respectively. Each schedule covers 62,208 dependent checks.

## Reproduce with a CPU

Run these commands from this folder with unused output paths, CPython 3.12.16 and the [pinned packages](../../../requirements.txt). The first group checks one historical and one fresh panel and regenerates all follow-up purchases, scores, aggregates and intervals from the archived first-stage records. The second also reruns the first stage.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B check.py
python -B -m unittest -v test_label
python -B analyse.py records /tmp/rca-label-analysis
diff -r analysis /tmp/rca-label-analysis
python -B table.py analysis | diff table.tex -

python -B run.py /tmp/rca-label-full --workers 3
python -B package.py /tmp/rca-label-full /tmp/rca-label-records
diff -r records /tmp/rca-label-records
```

The [standard-library check](check.py) independently validates the first-stage prices, reported classification means and all 108 contrasts, as well as the audit grid, endpoint decisions, costs and totals. The [table generator](table.py) reproduces the supplement table.

The generation script sets OpenMP and BLAS threads to one. It writes clocks outside the deterministic records. For concurrent execution, [tail_workers.py](tail_workers.py) can process seeds from the end of the list with additional workers while [run.py](run.py) works forward. For example, start `python -B tail_workers.py /tmp/rca-label-full /tmp/rca-label-tail --workers 2` after the first run has written its design. To replay completed blocks concurrently, run `python -B analyse.py /tmp/rca-label-records /tmp/rca-label-analysis --live /tmp/rca-label-full /tmp/rca-label-tail` using new output paths in place of the packaging and analysis commands above. Both producers execute the same function. Packaging checks that overlapping blocks agree byte for byte and writes each seed once, in ascending order. Live replay compares every analyzed row with its final packed version. The single-producer commands reproduce these same scientific records.

During the reported run three forward and two reverse workers were joined by one additional worker using [bridge.py](bridge.py). This optional process runs the same evaluator on unfilled interior seeds. A representative command is `python -B bridge.py /tmp/rca-label-full /tmp/rca-label-tail /tmp/rca-label-middle` after each end has finished at least one seed, on a shared filesystem supporting hard links. It keeps a link to the continuing forward stream and makes the complete contiguous prefix available to the reverse producer and verifier. This changes scheduling only. No clocks enter the scientific aggregates. The [execution record](execution.json) gives the observed clocks on a shared virtualized CPU. All 64 distinct seeds were available after 1,689.81 seconds from writing the design. The producer streams completed 66 blocks in total. The two overlapping seeds, 881220034 and 881220052, had identical purchase and prediction records across producers. We stopped the remaining redundant forward execution after checking the complete grid.

## Policies and charges

- The [original four policies](../../../recorded/study.py) use logistic classification after uniform verification, pilot-adjusted uncertainty ranking, [CALM-TS and SALIENT](../../../labeling/METHODS.md). The two selective methods retain automatic acceptance and abstention status separately from completed classification. SALIENT can stop before using its full budget. Its repeated representation, pilot-embedding and booster fits are memoized within each seed and panel only when the inputs, shapes, layouts, data types and random state coincide. Cache hits also restore the post-fit random state. No purchases are skipped. The tests compare an uncached replay of a new panel and all three caps, and compare 27 saved historical outcomes from the original studies with this implementation.
- [CHASe and local margin ranking](../../../venues/tkde/README.md) use the same three-client learner. Each buys 36, 58 or 87 trusted labels, as do the uniform and uncertainty controls.
- [Dual-view fusion](../../../venues/tkdd/README.md), the public view and the proxy view use identical purchases. One acquisition gives three predictions. Each prediction is charged the complete cost of the shared design. They buy 24, 32 or 62 trusted labels at the three caps.
- Each request starts with a new access ledger, except the shared dual-view design just described. A trusted answer costs 40 units. Proxy entries cost 1, 2 and 4. Caps equal 25%, 40% and 60% of a full 5,840-unit verification. The historical bank of 115 labels costs 4,600 units once. Records show spending both with and without that charge.

## What is measured

The [design](records/design.json) gives the new start seed, draw count and policies at the top level. Its nested `recorded` field identifies the original 16-draw reference protocol. The [first-stage records](records) contain one row per seed, panel, cap and classifier. Each of the four files contains 16 seeds. The `calls` column encodes a sequence of pairs of row IDs and source IDs, both zero-based. Source 0 is trusted. The digest covers purchased values in row-major order. The hexadecimal `pred_bits` and `accepted_bits` fields encode row indicators in NumPy's big-endian bit order, padded with six trailing zero bits. Unverified, unaccepted rows are abstentions for the two selective methods. The [analysis](analyse.py) checks all pilots, counts, charges, row IDs, source IDs, digests, partitions and predictions against the authenticated archive. Purchased cases must be correct.

The [primary summary](analysis/summary.csv) reports the percentage of all decisions still incorrect after completion, the error percentage on each method's own unverified subset, expenditure, label count and the signed and absolute errors in the prevalence estimate in percentage points. The [selection table](analysis/selection.csv) pools acceptance counts and errors across requests. There is no risk guarantee on automatically accepted cases. [Panel means](analysis/by_panel.csv) separate task, view and historical bank. [Seed means](analysis/by_seed.csv) retain the paired acquisition unit.

For the [follow-up](../est/audit.py), each method locks the fraction of its completed classifications that mark a reference error. The [five-look procedure](../../../recorded/verification.py) and a separate single-final-look procedure each begin with the deterministic feasible range. Each uses a fresh permutation of unverified labels, generated with the pair (seed, 907152). They share this order and inspect exact hypergeometric tails at 0.005 and 0.025 per side, respectively. Requests at radii 0.05, 0.10 and 0.20 pay for their own prefixes up to 4,380 units including the initial purchases and excluding the historical bank. Each schedule's guarantee is for the locked fraction under that schedule. It does not cover choosing between schedules after viewing the follow-up.

The four audit files under [analysis](analysis) align with the acquisition blocks. They identify the terminal prefix length, observed count in that prefix, retained lower and upper total counts, total tariff, return indicator and erroneous-return indicator. A miss requires a return whose locked estimate differs from the true fraction by more than the requested radius. [Certificate counts](analysis/certificates.csv) and [totals](analysis/totals.csv) keep all requests including failures. [Matched comparisons](analysis/matched.csv) also report spending conditional on joint return. The hypothetical requests share labels and are dependent.

## Paired uncertainty

[All 108 classification contrasts](analysis/contrasts.csv) give method minus reference in percentage points across the 36 pairs at each of three caps. The [return-rate](analysis/one_minus_five_success.csv) and [all-request cost](analysis/one_minus_five_tariff.csv) families each contain 81 contrasts, one final look minus five looks, in percentage points and tariff units respectively. All three families use the [same resampling routine](../est/stats.py). For each contrast, average the 12 paired panel differences within a seed. Resample 64 whole seeds with replacement 20,000 times using seed 28122026. In each family, use the 95th percentile of the maximum absolute centered bootstrap deviation divided by the corresponding bootstrap standard deviation. Multiplying each bootstrap standard deviation by this critical value gives approximate simultaneous 95% half-widths. Constant contrasts have no interval. MCSE uses the sample standard deviation of the 64 paired seed means divided by eight. Intervals quantify acquisition variation with this corpus fixed.
