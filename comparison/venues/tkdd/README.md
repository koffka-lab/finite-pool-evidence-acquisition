# TKDD comparison on paid incident verification

**Reproduction.** The [comparison guide](../../README.md#reproduction) describes the public per-request results and how to regenerate full event ledgers. Commands below that read all paid observations assume complete ledgers. See [the inventory](../../LEDGERS.csv) for the archived subset.

[Zhang, Jiang, Zhang and Webb (2025), Dual-View Learning from Crowds, ACM TKDD 19(3), Article 61](https://doi.org/10.1145/3712605) motivate keeping the individual worker response vector as a separate view alongside ordinary features and combining supervised predictions. The [authors’ institutional record](https://research.monash.edu/en/publications/dual-view-learning-from-crowds/) describes worker selection, augmentation and class-probability fusion. Our study tests the two-view probability fusion component. It uses model scores, complete purchased columns and trusted training outcomes. Human worker screening, missing crowd responses and integrated crowd labels are outside this experiment.

## Design

The [recorded experiment](../../recorded/README.md) supplies 12 panels of 146 shared incidents, 16 paired acquisition draws and three incremental caps. All sessions use the same pilot IDs and a separate initially empty paid ledger. For each decision, the target is whether the reference classifier made an error. The public feature view contains system and client indicators, confidence, margin and normalized entropy. The second view keeps separate scores for paid responses. Each is one minus the probability assigned to the reference decision by an alternative model. The models have related training histories, so their responses can be highly correlated.

Each session buys all sources on 15 pilot cases. Among the remaining cases it buys the longest affordable prefix of complete proxy columns by ascending price. Per-case prices are 1, 2 and 4 and trusted verification costs 40. All subsequent verification IDs follow the shared random permutation of unverified rows. Pilot and further trusted outcomes train two separate logistic fits on standardized features with fixed regularization C=1. A single-class training set gives a constant prediction. The policy marks an error when the mean of the two probabilities reaches 0.5. It overwrites verified rows with their observed answers. The classifier choices, averaging rule, dense purchase plan and uniform verification schedule are local design choices.

| Cap | Proxy columns after pilot | Trusted cases including pilot | Incremental price | Price including historical 4,600 |
|---:|---:|---:|---:|---:|
| 1,460 | 2 | 24 | 1,458 | 6,058 |
| 2,336 | 3 | 32 | 2,302 | 6,902 |
| 3,504 | 3 | 62 | 3,502 | 8,102 |

Two matched controls retain the complete bill and each use one view alone. Four external comparisons come from the recorded labeling benchmark. Each has the same cap and its own acquisition pattern. The [summary](results/summary.csv) reports the fraction of all decisions still wrong after correction in percent. Negative paired differences favor fusion. Uncertainty is conditional on these previously evaluated incidents. A simultaneous bootstrap with 20,000 replicates resamples the 16 complete acquisition draws, maintaining panel, cap and method pairing across all 18 contrasts. The critical value comes from the maximum absolute deviation divided by the bootstrap standard deviation across nonconstant contrasts. This excludes variation from new incident populations, predictor training and budget selection. The study is exploratory.

## Reproduce

Use the [locked versions and code hashes](protocol.json) from this directory. Commands below regenerate all 576 purchases in a fresh directory, compare replays and rebuild the paired analysis.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python test_study.py
python run.py check
python run.py run --output /tmp/tkdd-incident-replay
python run.py analyze --output /tmp/tkdd-incident-replay
diff results/summary.csv /tmp/tkdd-incident-replay/summary.csv
```

The four compressed record files contain all case and source requests, paid hashes, panel and draw IDs, per-system errors, false positive and negative counts, and predictions for each fit. The checked archive supplies queried values by index. Analysis independently recounts purchases and reruns each policy before joining the benchmark records by panel, seed and cap. [Benchmark digests](results/benchmarks.json) identify the original comparisons. The [unit tests](test_study.py) include changes to every unpurchased response, arithmetic and single-class checks.

## Findings

| Cap | Fusion error | Same purchases, public fit | Same purchases, proxy fit | Uncertainty-based verification |
|---:|---:|---:|---:|---:|
| 25% | 18.05% | 21.31% | 16.91% | 15.82% |
| 40% | 16.39% | 19.50% | 15.46% | 10.38% |
| 60% | 11.89% | 14.34% | 11.40% | 4.74% |

The proxy fit alone improved on averaging in all three budgets with identical purchases. Uncertainty-based verification performed better still, purchasing more trusted labels by omitting proxies. This distinction separates the contribution of probability fusion from the price paid for observing the second view.
