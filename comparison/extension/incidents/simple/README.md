# Public-score controls for the OpenRCA2 error rate

This post hoc analysis adds a fixed difference estimator and a regression estimator after inspection of the [nine earlier rules](../est/README.md). Both use the exact uniform purchases from that experiment. Every request pays for its own observations. No new cases, proxies, pilot labels, or acquisition orders enter the comparison. All results concern the same 146 incidents under the same simulated tariffs.

## CPU replay

Use CPython 3.12.16 with the [comparison dependencies](../../../requirements.txt). From this directory, choose an unused output directory.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest -v test_simple
python -B compare.py /tmp/public-score-comparison
diff -r results /tmp/public-score-comparison
~~~

The [earlier acquisition commands](../est/README.md) regenerate the nine original rules from scratch. The new analysis reads their four ledger chunks and saved request and audit rows. It reconstructs each of 2,304 uniform acquisition orders from its seed, checks the actual row order, purchased responses, hash, mean and tariff against the receipt, and recomputes both controls and all their follow-up decisions. The tests check the formulas by enumeration and independent regression, compare a real purchase with a modified hidden pool, and verify all new audit outcomes and pooled totals. The analysis refuses to overwrite an existing directory.

## Estimators and sampling

The public score is one minus the maximum probability of the frozen reference classifier. Each estimator adds a slope times the difference between the public population and sample means to the sample mean of the error indicator. The difference estimator fixes the slope at one. Regression fits an intercept and unregularized slope to the entire sample, using zero slope when all sampled public scores coincide. Neither slope nor estimate is clipped. A fixed slope gives design-unbiased estimation under uniform sampling. We make no such claim for the fitted slope.

The 64 acquisition seeds run from 881220001 through 881220064. The 15-case pilot is included among the 36, 58 or 87 paid labels, costing 1,440, 2,320 or 3,480 before the shared 4,600 historical charge. Both audits reuse the [original follow-up procedure](../est/audit.py), with a uniform permutation seeded by the pair of acquisition seed and 907152. Each schedule and radius charges its own prefix including the first stage and any exhausted request. The total cap of 4,380 excludes the training bank. A schedule must be chosen before follow-up to invoke its guarantee.

Each pooled MAE weights the 12 panel versions and 64 orders equally. The [paired bootstrap](../est/stats.py) resamples 64 whole acquisition blocks 20,000 times with seed 28122026. Intervals use the 95th percentile of the largest absolute centered difference scaled by its bootstrap standard deviation in each family. The new MAE family includes all 55 unordered pairs of eleven methods across three caps. Each of the two schedule families includes eleven methods, three caps and three radii. Constant contrasts receive no interval. The new families incorporate the original nine rules. Their narrower original intervals remain archived separately. The intervals describe purchase variability on one corpus and cannot account for the choice of these additional methods after inspection.

## Results

- [Requests](results/requests.csv.gz) gives 4,608 additional estimates. The uniform_id links each to the [earlier request](../est/results/requests.csv.gz) and the same zero-based ledger row. [Audits](results/audits.csv.gz) gives 27,648 additional decisions keyed by request ID, looks and radius.
- [Summary](results/summary.csv) includes all 25,344 point estimates in aggregate. Ranks use unrounded MAE in percentage points. [Panel means](results/panels.csv) give each minimum equal credit in a tie. The two MultiPPI solvers sometimes agree exactly. A panel minimum is descriptive, and panels are dependent.
- [All 165 MAE contrasts](results/mae_contrasts.csv) subtract the base method from the listed method. Difference and regression have the lowest pooled means across the three caps. All nine contrasts among these two and finite-population Cross-PPI include zero in their simultaneous intervals.
- [Schedule cells](results/schedule.csv), [totals](results/schedule_totals.csv) and [discordant pairs](results/discordant.csv) aggregate all 152,064 checks. The [return](results/schedule_return_pp_contrasts.csv) and [cost](results/schedule_tariff_contrasts.csv) contrasts subtract five looks from one. These summaries already include the nine-method experiment.
