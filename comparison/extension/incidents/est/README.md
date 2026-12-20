# Error-rate estimation on the recorded OpenRCA2 pool

This page documents the original nine-method panel. The [expanded eleven-method analysis](../simple/README.md) includes two simpler estimators and new simultaneous intervals. See the [updated results](../../RESULTS.md) for all methods.

The extension evaluates nine point estimates on 64 new acquisition seeds (881220001 through 881220064), 12 versions of the same 146 decisions and incremental caps of 1,460, 2,336 and 3,504. The [original protocol](../../../recorded/README.md) gives the data audit, public features, prices and historical charge. The acquisition unit is a seed shared across methods, versions and caps. All results concern this fixed population and the simulated prices. These are exploratory analyses after examination of the original results.

## Reproduce on CPU

Use CPython 3.12.16 and the [pinned packages](../../../requirements.txt) from the comparison directory. Run from this folder with unused output paths. No downloads of additional data are needed. The first commands verify the saved purchases and regenerate the scientific outputs, including follow-up. The second group reruns every acquisition and verifies the split ledgers. The one-piece intermediate can live outside the checkout.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B check.py
python -B -m unittest -v test_extension
python -B analyse.py ledgers /tmp/incident-est-results
diff -r results /tmp/incident-est-results

python -B acquire.py /tmp/incident-est-single --workers 2
python -B pack.py /tmp/incident-est-single /tmp/incident-est-ledgers
diff -r ledgers /tmp/incident-est-ledgers
```

The tests compare archived purchases and point estimates for all eight inherited rules in one matched cell, change unpaid responses and held-out labels, enumerate both one-look tail errors in every binary population up to size 25 and check the paired bootstrap. Across all new runs, [analyse.py](analyse.py) checks prices, pilot access, coverage of all cells and purchased response hashes, then reconstructs both cross-fitted estimates from fold membership, saved coefficients and paid responses. The [ledger files](ledgers) contain 16 complete seed blocks each. Each row includes the exact order and source columns of all purchases, an SHA-256 digest of the purchased cells in row-major order, and method diagnostics. No clock is embedded in the ledgers.

## Design

The original uniform, pilot-calibrated, MultiPPI, AM-PPI and PPAT rules are joined by the independent [dual solver](../../../estimation/VALIDATED_MULTI.md) for MultiPPI, PPAT with its one deployment proxy in the pilot, and two versions of the [cross-fitted estimator](../../../venues/icdm/README.md). The finite-population version uses the actual subtotal of all paid labels plus the size of the unverified complement times its estimated error rate. It has the same paid rows and folds as the original cross-fitted version. The implementation preserves estimates outside the unit interval. Solver and fold status counts are in [checks.json](results/checks.json).

Each frozen estimate is checked at radii 0.05, 0.10 and 0.20 under two separate verification schedules. The five-look schedule uses the original routine. The single fixed look uses a 0.025 tail on each side at the final affordable sample size, after the same free deterministic check. Both use the same fresh ordering, seeded with the pair (acquisition seed, 907152), after deleting previously paid labels. Each hypothetical request pays for its own prefix through success or exhaustion. The 4,380-unit cap includes the initial stage and excludes the shared historical bank of 4,600. The coverage argument applies to each schedule separately. A choice between schedules after observing the follow-up labels is outside this guarantee.

## Reading the results

- [Requests](results/requests.csv.gz) maps the zero-based acquisition ID to each estimate, truth, absolute error and actual cost. The [one-look](results/audit_1.csv.gz) and [five-look](results/audit_5.csv.gz) files use the same ID. They include the sample size, observed count, retained endpoints in whole-population counts, radius and tariff at the decision.
- [Summary](results/summary.csv) and [panel outcomes](results/panels.csv) use percentage points for MAE, RMSE and mean signed error. [All 108 MAE contrasts](results/mae_contrasts.csv) subtract the indicated base from the indicated method.
- [Schedule cells](results/schedule.csv) and [totals](results/schedule_totals.csv) retain unsuccessful requests and their spending. [Joint outcomes](results/joint_schedule.csv) give both returns and discordant pairs, with mean cost differences conditional on joint return. [Return-rate contrasts](results/schedule_return_pp_contrasts.csv) in percentage points and [all-request cost contrasts](results/schedule_tariff_contrasts.csv) in tariff units subtract five looks from one.
- [Stress results](results/stress.csv) and [seed blocks](results/stress_by_seed.csv.gz) compare uniform minus pilot-corrected MAE on the original 16 and expanded 4,096 seeds. The latter start at 881220001 and include the first 64. Vectorized estimates match the 1,152 original and 4,608 newly acquired uniform and pilot-corrected losses within 1e-8 points. The extra stress draws concern these two estimators only, without follow-up.
- Approximate 95% simultaneous intervals use 20,000 complete seed-block bootstrap draws (seed 28122026). The maximum absolute deviation from the observed mean, scaled by each contrast's bootstrap standard deviation, gives the common 95th percentile. Separate families cover all MAE pairs, 81 return contrasts, 81 spending contrasts and each three-cap stress comparison. Zero-variation cells have no interval. The MCSE is the sample standard deviation of paired seed means divided by the square root of the seed count. Dependence between methods and panel versions persists within each block.
