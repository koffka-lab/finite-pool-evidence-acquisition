# What wins under each objective?

All comparisons use paid observations. A smaller error or a lower cost at equal service is preferable. The intervals below address sampling or acquisition variability on the indicated populations. They are approximate simultaneous 95% intervals within separate endpoint families. An unclear difference leaves the ranking unresolved. It does not establish equivalence.

## Full matrix at radius 0.10 and a 25% cap

All five rules served all 64 requests per task. Cost is the mean percentage of a trusted census. Error is the mean Frobenius norm of the estimation error. Differences are the named method's cost minus adaptive cost in census percentage points.

| Task | Rule | Cost | Error | Difference and interval | Adaptive cheaper / equal / costlier |
|---|---|---:|---:|---:|---:|
| Coarse | Adaptive | 0.989 | 0.02871 | Reference | — |
| Coarse | EffECXtive | 0.989 | 0.02871 | 0.0000 | 0 / 64 / 0 |
| Coarse | Fixed limit | 1.081 | 0.02871 | 0.0928 [0.0892, 0.0963] | 64 / 0 / 0 |
| Coarse | First affordable | 8.739 | 0.02633 | 7.7506 [7.6084, 7.8928] | 64 / 0 / 0 |
| Coarse | Gold only | 8.739 | 0.02633 | 7.7506 [7.6084, 7.8928] | 64 / 0 / 0 |
| Fine | Adaptive | 3.755 | 0.02911 | Reference | — |
| Fine | EffECXtive | 3.769 | 0.02930 | 0.0146 [-0.0707, 0.0999] | 50 / 0 / 14 |
| Fine | Fixed limit | 3.946 | 0.02911 | 0.1908 [0.1728, 0.2088] | 64 / 0 / 0 |
| Fine | First affordable | 9.266 | 0.02828 | 5.5110 [5.2421, 5.7798] | 64 / 0 / 0 |
| Fine | Gold only | 9.266 | 0.02828 | 5.5110 [5.2421, 5.7798] | 64 / 0 / 0 |

Adaptive stopping beat the fixed limit and first affordable rule at this radius. EffECXtive tied on coarse tasks. The two adaptive rankings were unresolved on fine tasks. The first affordable rule and gold-only used identical purchases here. Gold had lower observed errors with intervals that included zero for the differences.

On [64 separate test worlds](retune/results/test.csv) after [selecting limits](retune/results/development.csv) on 16 development worlds, adaptive beat the selected fixed rule on all 64 pairs per resolution. It spent 1.022% versus 1.141% for coarse tasks and 3.771% versus 3.957% for fine tasks. Savings were 10.41% and 4.70%. The [simultaneous intervals](retune/results/contrasts.csv) compare each pair of rules conditional on the selection. The inherited 64 limit was also cheaper on average than the selected 56 on coarse tasks, with an inconclusive difference. Both limits were 64 for fine tasks.

At radius 0.05 and a 10% cap, first affordable served 16 fine requests, EffECXtive 12, fixed seven, adaptive six and gold none. At a 25% cap all four calibrated methods served 64. EffECXtive missed once when its confidence set excluded a true channel. [All 60 cells](matrix/results/cells.csv) and [48 paired comparisons](matrix/results/contrasts.csv) include failed bills and jointly served pairs.

## A single coordinate

The dictionary pilot achieved the lowest observed error under both caps. The centered controller spent only 0.989% of census to reach the full-matrix radius. The table compares coordinate MAE in thousandths. The assessment of the named alternative relative to centered adaptive uses a family of 16 paired differences.

| Rule | MAE at 10% | MAE at 25% | Error vs centered at 10% / 25% |
|---|---:|---:|---|
| Centered adaptive | 8.308 | 8.308 | Reference |
| Dictionary pilot | 2.119 | 1.444 | lower / lower |
| Capped projection | 3.754 | 2.823 | lower / lower |
| Uniform gold | 7.526 | 4.468 | unclear / lower |
| MultiPPI | 7.878 | 4.125 | unclear / lower |
| MultiPPI, dual solver | 7.912 | 4.175 | unclear / lower |
| AM-PPI | 10.988 | 6.273 | unclear / unclear |
| PPAT | 11.987 | 3.088 | unclear / lower |
| PPAT, one proxy | 6.630 | 2.814 | unclear / lower |

[All costs and paired intervals](coordinate.csv) use the same 64 worlds, with 128 successful centered returns. Under the original bound, strict local limits admitted 0/64 and 60/64. The separate capped projection reduces production when needed and can lose its guarantee. It beat all six sampling and proxy controls at 10%, with only uniform gold clearly behind it at 25%. The dictionary pilot beat it at both caps. See the [separate 14 comparisons](scalar/results/contrasts.csv).

## Recorded images

On one 1,280-image evaluation split, centered adaptive used 4.24% of census under learned sources compared with 4.65% for fixed and 18.83% for gold-only. Including the 517 training and pilot labels raised adaptive to 44.63%. Gold then cost less and was more accurate. The learned-source model lacks a justified conditional guarantee. Shared batch effects caused seven adaptive misses out of 64 and a 35% shift to zero caused 64. [Every scenario](real/results/cells.csv) includes both bounds and the charged totals.

## OpenRCA2

Each entry is a mean over 64 paired acquisition orders on 12 versions of the same 146 incidents. The last column describes whether the named method had lower or higher error than the reference named in the header, or an unclear difference, in increasing budget order. The rate family has 165 contrasts and the decision family 108. The new difference and regression controls were chosen after inspecting the same incident pool. Difference had the smallest mean rate error at 25% and 60%, regression at 40%. No interval among those two rules and finite-population Cross-PPI excluded zero. Uncertainty sampling beat every decision comparator at all three caps. The methods are adaptations on these data.

### Error-rate MAE in percentage points

| Method | 25% | 40% | 60% | Error vs Finite-population Cross-PPI |
|---|---:|---:|---:|---|
| Difference | 4.734 | 3.273 | 2.116 | unclear / unclear / unclear |
| Regression | 4.782 | 3.238 | 2.117 | unclear / unclear / unclear |
| Finite-population Cross-PPI | 4.914 | 3.259 | 2.122 | Reference |
| Uniform verification | 5.306 | 3.754 | 2.412 | unclear / higher / unclear |
| Cross-PPI | 5.130 | 3.568 | 3.090 | unclear / higher / higher |
| MultiPPI, dual solver | 6.368 | 3.625 | 2.256 | higher / unclear / unclear |
| MultiPPI | 6.366 | 3.646 | 2.257 | higher / unclear / unclear |
| Pilot correction | 6.308 | 3.805 | 2.216 | higher / higher / unclear |
| PPAT, one proxy | 6.279 | 3.792 | 2.385 | higher / unclear / unclear |
| AM-PPI | 6.745 | 3.800 | 2.431 | higher / unclear / unclear |
| PPAT | 6.851 | 3.852 | 2.448 | higher / unclear / unclear |

[All paired comparisons](incidents/simple/results/mae_contrasts.csv)

### Incorrect completed decisions in percent

| Method | 25% | 40% | 60% | Error vs Uncertainty |
|---|---:|---:|---:|---|
| Uncertainty | 15.714 | 10.313 | 4.747 | Reference |
| Local margin | 17.608 | 11.673 | 6.940 | higher / higher / higher |
| CHASe | 18.987 | 14.200 | 9.469 | higher / higher / higher |
| Uniform + logistic | 18.925 | 14.542 | 9.576 | higher / higher / higher |
| Proxy view | 16.957 | 15.570 | 10.970 | higher / higher / higher |
| CALM-TS | 18.499 | 16.429 | 10.715 | higher / higher / higher |
| Dual-view fusion | 18.195 | 16.531 | 11.351 | higher / higher / higher |
| SALIENT | 20.712 | 17.775 | 16.510 | higher / higher / higher |
| Public view | 21.559 | 19.769 | 13.745 | higher / higher / higher |

[All paired comparisons](incidents/label/analysis/contrasts.csv)

### Matched mechanisms

* Local margin produced fewer incorrect decisions than the CHASe adaptation by 1.380, 2.527 and 2.528 percentage points at the three caps. The learners shared the same client structure.
* Fusion improved on the public view by 3.364, 3.238 and 2.394 points but trailed the proxy view by 1.238, 0.961 and 0.381 points with identical purchases. All nine paired intervals across these three comparisons excluded zero.
* At 40%, uncertainty and local margin each bought 58 trusted labels. The margin policy estimated prevalence more accurately (5.48 versus 9.21 points MAE). Five looks returned 313 versus 102 certificates out of 768 per method at radius 0.10.

### Follow-up after locking a prevalence estimate

A final look gives more returns across the numerical locks at radius 0.10 (14,169 versus 10,428 out of 25,344) at higher average cost (4,358.85 versus 4,270.96). The corresponding erroneous returns are eight and four. These are repeated dependent decisions. The guarantee concerns an erroneous return on a given request. It does not bound the fraction wrong among the returns. The labelers' follow-up certifies an aggregate fraction, never the individual predictions.

For the rates derived from completed decisions, the final look yielded 5,581 returns and 27 misses versus 3,855 and 16 at the same radius.

[Rate-estimate audits](incidents/simple/results/schedule_totals.csv) · [Classification audits](incidents/label/analysis/certificates.csv) · [4,096-draw sensitivity](incidents/est/results/stress.csv) · [Reproduction](README.md)
