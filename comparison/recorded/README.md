# Verification of archived OpenRCA2 decisions

**Reproduction.** The [comparison guide](../README.md#reproduction) describes the public per-request results and how to regenerate full event ledgers. Commands below that read all paid observations assume complete ledgers. See [the inventory](../LEDGERS.csv) for the archived subset.

The subject is a fixed population of 146 model decisions. We ask which decisions to verify, how accurately each policy estimates the error fraction, and how much additional verification establishes a requested radius for its locked estimate. These are simulated purchases on recorded data. The study reuses the old evaluation split, so it remains exploratory. It does not claim new telemetry, previously unseen incidents, fresh language-model calls or retraining of the archived reference models.

## Evidence and design

[Input checks](records/input_check.json) bind the original archive, 12 panel hashes and 96 exact score comparisons. [pools.py](pools.py) reads only the repository copy of the compact OpenRCA2 data. The archived loss difference between reference and alternative for a case is the logarithm of the ratio of the two probabilities at the true class. The evaluator takes the intersection of the classes consistent with all 12 differences for a given task and system at tolerance 1e-10. A nonunique or missing label aborts the run. All 292 case-resolution combinations have one matching class. The recovered reference is used solely by the evaluator and the pay-per-query provider. Accuracy and cross-entropy reproduce exactly at the original client weights. The new target assigns each incident equal weight. See the [original provenance](../../DATA_PROVENANCE.md) and [third-party notices](../../THIRD_PARTY_NOTICES.md).

One frozen training bank contains 115 historical labels at 40 units apiece. The common historical charge of 4,600 is added once to the measured new expenditure in the request table. Primary incremental caps are 1,460, 2,336 and 3,504. An initial pilot supplies 15 random indices. The policy pays 40 per verified case and 1, 2 or 4 per optional model response. These prices are explicit scenarios. The evaluated reference probabilities already exist. The optional responses use one minus the opposite-view reference, same-view guarded and opposite-view guarded probabilities at the original top decision, in that order. The provider caches paid entries. The score vectors can agree because they are derived from related fitted models.

Two resolutions, two views, three original bank seeds and sixteen independent acquisition randomizations give 192 evaluations per method and budget. Views, models, tasks and repeated audits share incidents. Each randomization uses common pilot indices across methods, with separate ledgers. Actual paid patterns differ after the pilot. The randomization unit for uncertainty is the entire acquisition draw, preserving dependence across the 12 versions of the same corpus.

## Files and interpretation

- [Primary protocol](protocol.json) fixes code hashes, prices, fees, draws, estimands and interpretation. [Study](study.py) applies five estimators and four labeling policies. The two simple labeling policies are logistic classification after random verification and verification closest to a pilot-adjusted uncertainty boundary. The simple scalar references are uniform trusted sampling and a pilot-fitted correction using the public score. See [estimator details](../estimation/README.md) and [labeling adaptations](../labeling/METHODS.md).
- [Primary records](records/) contain 5,184 complete first-stage requests. Each line in a draw archive gives the identities of the charged rows and columns, pilot and randomization, scores, diagnostics, receipt hash, processor time and tariff. Observations can be recovered from the checked archive by index.
- [Additional audit protocol](secondary_protocol.json) was locked during the first-stage run. [verification.py](verification.py) reconstructs every paid cell and runs a PPAT sensitivity restricted to its single deployment proxy, adding 576 requests. [dual.py](dual.py) repeats all 576 MultiPPI fits with an independent numerical check after observing solver status warnings. The original results are retained. The tolerance checks continuous allocations before integer rounding. See [solver notes](../estimation/VALIDATED_MULTI.md).
- Secondary records generated in `validation/` and [solver records](dual_results/) include follow-up verification paths. Lock the error-rate estimate or fraction of predicted errors. Draw a fresh simple random permutation of all unresolved gold labels. At five scheduled looks invert equal-tailed hypergeometric tests using exact integer counts and 0.005 per tail. Before sampling use the deterministic feasible range. Return only when all retained rates are within the requested radius. Prefix costs include all observations used up to that point. Failed requests keep their spending. The total cap for initial purchases and follow-up is 4,380 units. The 19,008 radius requests reuse the same path per estimate. No interpretation as 19,008 independent trials is warranted.
- [First-stage results](results/primary.csv), [disaggregated panels](results/by_panel.csv), [gate dispositions](results/selection.csv), [paired contrasts](results/contrasts.csv), [all certificate results](results/certificate.csv), [joint returns and paired costs](results/joint_cost.csv), [validation checks](results/checks.json) and row-level data are available under results. Absolute error in the estimated rate and the fraction of wrong completed case decisions answer different questions. The acquisition orders are resampled as 16 paired blocks for 20,000 bootstrap draws, using a separate maximum-standardized family for each endpoint. The intervals concern Monte Carlo variation with the corpus fixed.
- [Tests](TEST_RESULTS.txt) cover exact tails for all finite populations up to size 25, paid access, hidden outcome invariance and archive reconstruction. [Replay](REPLAY.txt) regenerates 33 complete matched runs, including their paid ledgers and output scores, excluding clocks.

## Reproduce

Use the versions in the protocol. Run from this folder, choosing unused output directories. The first group verifies the saved runs and rebuilds the tables. The second regenerates all purchases.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test_audit.py
python replay.py
python analyse.py --output /tmp/rechecked-incident-tables
diff -r results /tmp/rechecked-incident-tables
mkdir -p /tmp/incident-tex
python tables.py /tmp/rechecked-incident-tables /tmp/incident-tex

python study.py run --output /tmp/incident-primary --workers 3
python verification.py run --input /tmp/incident-primary --output /tmp/incident-audit
python dual.py /tmp/incident-dual
python analyse.py --records /tmp/incident-primary --validation /tmp/incident-audit --dual_results /tmp/incident-dual --output /tmp/incident-fresh
```

New executions measure fresh CPU clocks. They reuse the declared historical decisions and acquisition randomization seeds.

