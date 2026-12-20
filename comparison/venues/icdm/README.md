# Paid cross-fitted corpus-rate estimation on OpenRCA2

**Reproduction.** The [comparison guide](../../README.md#reproduction) describes the public per-request results and how to regenerate full event ledgers. Commands below that read all paid observations assume complete ledgers. See [the inventory](../../LEDGERS.csv) for the archived subset.

This exploratory comparison adapts Wang et al. (ICDM 2026) to the fixed error rate of 146 archived incident decisions. [Source mapping](SOURCES.md) identifies the exact formulas and changes. The design reuses previously analyzed cases and acquisition seeds. It adds a secondary analysis without changing the recorded study or its original inference families.

## Results

Each row averages 192 requests, covering two tasks, two views, three previously trained banks and 16 acquisition randomizations. Errors are absolute percentage points. Lower values are better.

| Cap | Labels | Additional cost | Cross-PPI | Pilot correction | Uniform | Cross-PPI minus pilot correction, simultaneous 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| 25% | 36 | 1,440 | 4.467 | 5.533 | 4.350 | −1.066 [−1.813, −0.319] |
| 40% | 58 | 2,320 | 3.642 | 3.258 | 3.085 | +0.385 [−0.369, 1.138] |
| 60% | 87 | 3,480 | 3.001 | 2.084 | 2.212 | +0.917 [0.239, 1.596] |

The cross-fitted method improved on pilot correction at the smallest cap. At the largest cap both references had lower error. The [six paired contrasts](results/contrasts.csv) use 20,000 bootstrap draws of 16 complete acquisition blocks and a maximum absolute standardized statistic, with the corpus fixed. These approximate intervals describe randomization variability and exclude uncertainty about new incidents or training banks.

## Procedure and numerical checks

Each decision has a public score equal to one minus the frozen model's highest probability. Using the same uniform 15-case pilot and subsequent ordered purchases as both scalar controls, each policy pays 40 units per gold response. It uses no extra predictor queries. The recorded bank cost of 4,600 is common. The three incremental budgets are 1,460, 2,336 and 3,504. The program checks actual indices, hashes, prices and seeds for both original ledgers on every paired request.

The estimator uses five randomly shuffled folds of the paid cases. Each training split fits an intercept and slope to the log-odds of the public score clipped to [0.000001, 0.999999]. For each unverified case, the procedure averages all five calibrated predictions. The final estimate adds the mean out-of-fold residual on the verified cases to the mean of these predictions over the unverified complement. The coefficient is one. The code retains the score-shift diagnostic and leaves estimates unclipped. All estimates were inside the unit interval.

The initial unpenalized numerical run exhibited separation in six training folds, all at the lowest cap. A finite maximum likelihood estimate need not exist in such folds. We therefore added half the squared slope on the standardized predictor to the summed negative log likelihood only for separated folds. The [initial sensitivity](unpenalized/summary.csv) retained the original numerical fits and yielded 4.489 points at 25%, with the other caps unchanged. The software also supports constant responses by clipping the limiting probability and constant scores by returning the fitted intercept. Neither case occurred. Of the 2,880 fits, 21 terminated without the optimizer's success flag. Each fit had to satisfy the score tolerance and an independent numerical check.

Independent verification locks each estimate before five possible follow-up looks using the [same hypergeometric procedure](../../recorded/verification.py) within a total 4,380-unit cap. At radii 0.05, 0.10 and 0.20, [return counts](results/audit_summary.csv) sum to 0, 263 and 570 out of 576. No returned estimate missed its target. This audit uses separate randomized purchases and makes no claim about the native method's asymptotic coverage. It shares a verification path across radii.

## Reproduction

Use the [recorded environment and source hashes](results/manifest.json) and run the following from this folder, choosing fresh directories.

```sh
python -B corpus.py reproduced
python -B corpus.py --unpenalized sensitivity
python -B test_corpus.py
diff -r results reproduced
diff -r unpenalized sensitivity
```

The [tests](TEST_RESULTS.txt) check withheld-label invariance, held-out calibration, constant scores, ledger replay, hashes and independent solution of the calibration equations. The regenerated receipts store paid rows, fold memberships, coefficients, diagnostics, and verification paths. [Per-request outcomes](results/requests.csv), [panel summaries](results/panels.csv) and [follow-up outcomes](results/verification.csv) retain every request.
