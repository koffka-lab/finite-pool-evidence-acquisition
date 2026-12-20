# Enforcing the two scalar allowances before acquisition

This post-evaluation comparison uses the same 64 synthetic populations (731220001 through 731220064), public normalized features, coarse map, indexed draws and client-specific prices as the [original projection](../../projection/README.md). Each population contains eight equally weighted clients of 1,024 observations. The estimand is the finite mean of the first normalized feature times the indicator that the fine label lies in the first family, the zero-indexed coarse moment entry M[0,0]. The independent sampling unit for uncertainty is a world. Each policy operates without access to another policy’s bill, observations or outcomes. The design was chosen after the earlier results were available, so the intervals describe this follow-up.

## Main results

| Client cap | Pooled returns | Local returns | Capped projection spent | Capped projection MAE | Dictionary control MAE |
| --- | --- | --- | --- | --- | --- |
| 10% | 37/64 | 0/64 | 5.90% | 0.003754 | 0.002119 |
| 25% | 64/64 | 60/64 | 9.33% | 0.002823 | 0.001444 |

The capped point estimate covers all 64 worlds. Production was reduced below the certified plan in every 10% request and four 25% requests. The fixed dictionary pilot used the entire allowance and achieved lower MAE at both caps. Both simultaneous intervals excluded zero in its favor. The six original scalar comparisons favored the capped projection at 10%. At 25% only uniform gold had a significantly larger MAE under the same interval procedure.

## Policies and accounting

For each client the hard limit is 10% or 25% of the cost of buying all its gold labels. Prices are 40 for gold, 1 for a coarse response and 4, 12 or 24 for a fine response, times a client multiplier. Every adaptive arm starts with the paid audits from the original shared policy at epoch zero, coarse resolution and requested radius 0.10, rerun separately at each allowance. The cap is set **before** calibration. Each client can spend at most one fifth of its allowance on up to 64 audits. A fresh weak draw on an existing gold anchor pays the source tariff again. The only cached computation in the planner is a deterministic mutual information function keyed by its numerical inputs.

- **pooled** applies the original global certificate gate after planning. Unused money at another client can finance an overage. We report this as a separate diagnostic.
- **local** requires the same certified plan to fit every client's remaining allowance. Both gates keep all audit charges on failure and buy no production after rejection. Their scalar errors condition on returns.
- **capped** is a point estimate for all worlds. At each client keep the planned source and decoder and buy the lesser of the planned count and the number affordable after auditing. The eight counts are fixed before production. A reduction forfeits the reported radius guarantee. No other arm's realized bill or outcomes enter this rule. When the full plan fits, the local certificate and point estimator use the identical production block. Branches start from the same paid calibration history and each is charged for it in full.
- **dictionary** has the same channel rates and the option to buy fresh repeats. It buys 32 random gold and family pairs per client using the common pilot order. It selects the maximum-likelihood family replacement rate among 0.10 and 0.55 by scoring the observed matches with probability 1−3r/4 and each particular mismatch with r/4. Ties go to the first listed rate. It spends the remaining allowance on independent passes through the other 992 cases in random order, stopping within the last pass. It uses the exact pilot total plus 992 times the mean of the first normalized feature times (first-family response indicator − r/4)/(1−r). Divide this sum by 1,024 and average the eight client values. Profile selection can be wrong. There is no certificate.
- The six unchanged scalar comparators are uniform gold (**gold_srs**), MultiPPI (**multippi**), AM-PPI (**amppi**), common-pilot PPAT (**ppat**), one-proxy PPAT (**ppat_minimal**) and dual-checked MultiPPI (**validated**). See [estimator details](../../estimation/README.md). The latter two were originally sensitivities. They enter the same interval family as the other point contrasts here.

## Production and verification

Use the [pinned comparison environment](../../requirements.txt) with CPython 3.12.16. From this directory choose previously absent destinations. Each command runs on the CPU, with BLAS and OpenMP limited to one thread.

```sh
python -B test_caps.py -v
python -B verify_receipts.py
python -B report.py --output replay
diff -r results replay
python -B render.py replay | cmp table.tex -
```

To run the acquisitions anew and verify the evidence, use the following.

```sh
python -B acquire.py --output fresh
python -B pack.py fresh regenerated.jsonl.xz
python -B report.py --records regenerated.jsonl.xz --output recalculated
diff -r results recalculated
python -B reacquire.py --output checked.jsonl
cmp reacquired.jsonl checked.jsonl
```

The original provider, software versions, menu, public feature hashes, measurement ledger manifests, complete target hashes and scalar targets are checked against the frozen records. The new compressed receipts include the full ordered calibration readings, plans, production codes, charges, scalar estimates and paired dictionary-control evidence. The public pilot permutation uses key 762511. Repeated passes use 731221199. Production follows the original key 640229. The packer removes deterministic case indices and repeat numbers from production and from the fixed-pilot control, then reconstructs each world byte for byte before writing. Each stored line includes the SHA-256 digest of the original uncompressed JSON. Checks cover local and pooled quotes, tariff arithmetic from action identities, refresh indices, and exact recovery of the archived 25% projected estimates.

An independent [estimate check](verify_receipts.py) rebuilds the 128 capped, 101 returned pooled and 128 dictionary estimates from public features, purchased codes and selected plans. It uses the scalar inverse for uniform replacement in place of the full decoder matrix and independently recomputes the pilot likelihood. The largest discrepancy among the 357 checks was 1.67 × 10⁻¹⁶. Local returns use the same purchased block as their capped counterpart.

For the external controls, the saved analysis reads the existing [primary](../../projection/records/), [pilot](../../projection/pilot_records/) and [solver](../../projection/solver_records/) archives, checks their manifests and recounts paid IDs. A separate CPU acquisition pass uses the original algorithms, fresh paid provider stores, and the original pre-purchase guard. The four PPAT executions per client share only a deterministic kernel calculation after paying separately for every input. No archived answers are passed to acquisition. The comparison checks the full ordered purchases (per source for the one-proxy pilot), raw response codes, costs, client estimates and aggregate estimates before emitting a digest per execution. The [reacquisition record](reacquired.jsonl) covers all 768 executions. All 6,144 client estimates and 768 aggregates matched exactly.

## Tables

- [World rows](results/worlds.csv) contain every estimate or abstention, absolute error, charge, highest client expenditure relative to its own census and counts of paid labels and weak draws.
- [Outcomes](results/outcomes.csv) average costs over all attempts. MAE and RMSE use returns only. Maximal client expenditure is a maximum across all eight clients and all 64 worlds.
- [All-world contrasts](results/contrasts.csv) express comparator absolute error minus the capped estimate's absolute error. Positive values favor the capped projection. The 14 contrasts share one approximate simultaneous 95% family. We resample 64 whole paired worlds with replacement 20,000 times using seed 731221217, standardize centered bootstrap estimates by the per-column bootstrap standard deviation and use the 0.95 quantile of the maximum absolute standardized deviation.
- [Return-conditional contrasts](results/conditional.csv) compare the controls with each certificate gate on joint returns using a separate simultaneous family across both gates and both caps, with the same world draws. Each draw recomputes its return denominator. No interval is reported with fewer than two joint returns, a zero denominator in any draw or bootstrap standard deviation at most 1e−14. Conditional values can change with the difficulty of the worlds that returned.
