# Constructive finite-channel result

This directory contains a mathematical strengthening of the finite-policy result. It is not a new empirical dataset study and does not modify the larger acquisition controller.

## Exact class and consequence

There is one target label `Y`, a nuisance state `H=(H1,...,H[m-1])`, one response per weak source, and one optional perfect query of `Y`. Sources `j<m` emit `Hj` with independent binary-symmetric error `eta[j]`; the last source emits `Y xor H1 xor ... xor H[m-1]` with its own independent binary-symmetric error. All responses are paid. No reference label is supplied free. The world space is the finite set `(Y,H)`, uniform for expected cost, with a separate error requirement in every world. Every weak query order, response-dependent stopping decision and decision to buy the perfect response is permitted.

Writing `C=sum(c[j])` and `r=(1-product(1-2*eta[j]))/2`, the exact cost–error frontier is the lower hull of three protocols:

| Protocol | Error in every world | Expected tariff |
| --- | ---: | ---: |
| Fair guess | `1/2` | `0` |
| Every weak source once, then parity | `r` | `C` |
| Exact target query | `0` | `G` |

For `C < G*(1-2*r)` and `delta <= r`, the optimum is `G*(1-delta/r)+C*delta/r`. It is attained by choosing the full weak protocol with probability `delta/r` and gold otherwise. When weak evidence lies above the gold–guess line, gold plus guessing is optimal. This is an exact policy over the stated full adaptive class, not merely a Bellman recursion or an optimization over a restricted family chosen in advance.

The proof is short because the class has a strong structural property: every proper weak subset leaves posterior target error exactly `1/2`, and every complete weak response leaves error exactly `r`. Arbitrary response-dependent action selection does not alter these posterior identities because its common policy factors cancel from the world likelihoods. Every policy is bounded below by the three-category posterior-risk program. The three legal protocols attain that lower bound with equal error separately in every world. Exact binary recovery and scalar-moment error at any radius `0 <= epsilon < 1/2` have the same optimal acquisition cost by rounding.

The consequence strengthens the earlier gap in two ways. Fix `m>=2`, confidence `delta`, and all source errors, with `eta[j] <= delta < r`. The vector buying every weak source and no gold satisfies **all target-separated pairs' KL, TV and pairwise posterior-floor constraints**. Nevertheless every valid common policy must buy gold with prior-average probability at least `1-delta/r`. Scaling only the weak tariffs to zero gives an unbounded multiplicative gap while the confidence, noise, world space, caps, horizon, perfect-query price and a sufficient path budget remain fixed. The composite posterior floor is exact in this class; the result does not claim that all information lower bounds fail.

For two sources with `eta1=eta2=delta=0.1` and `G=10`, the exact frontier at the requested confidence is `V=40/9+(5/9)*C` for `0<C<6.4`, then `V=8` for `C>=6.4`. At `C=0.01`, the exact cost is `4.45` while the pairwise relaxation admits cost `0.01`. The necessary and attained gold probability in the first regime is `4/9`.

## Files and labels

- `manuscript/novelty_constructive_policy.tex`: theorem `ncp:frontier`, corollary `ncp:fixedgap`, subsection `ncp:main`.
- `manuscript/supplement_sections/novelty_constructive_policy_proof.tex`: full proof, label `ncp:proof`; worldwise feasibility and numerical-check scope are explicit.
- `frozen_verification_protocol.json`: all verification cases and tolerances fixed before the first execution. Six illustrative tariff cases were added at the independent reviewer's request before any execution.
- `verify_constructive_policy.py`: exact rational posterior and per-world checks plus a separately constructed complete ordered-history realization-flow LP. The LP retains all weak query orders, outcome-dependent stopping and gold at every no-gold history. Immediate stopping after perfect target acquisition is proved without loss.
- `results/verification_summary.json`: source hashes, versions, counts and numerical residuals.
- `results/frontier_lp_checks.csv`: all 60 frontier checks.
- `results/fixed_confidence_separation.csv`: 12 fixed-confidence checks and attainable-versus-relaxed cost comparisons.
- `results/illustrative_frontier.csv`: six requested tariff examples, including the cost threshold and expensive-weak regime.
- `abstention_contract.md`: precise return-versus-abstention contract and its interpretation.
- `results/source_manifest.json`: SHA-256 hashes of these mathematical deliverables and manuscript drafts at handoff.

Run from the revision root with:

```bash
python novelty/theory/verify_constructive_policy.py
```

All **78** complete history LPs matched the formula. The largest has **633** ordered histories, **2,215** realization variables and **16** separate worldwise error rows. Maximum absolute objective discrepancy: `3.552713678800501e-15`. Maximum flow residual: `3.774758283725532e-15`. Maximum worldwise error excess: `7.077671781985373e-16`. Maximum nonnegativity violation: `0`. Exact rational checks additionally verify every unordered partial-response pattern in the declared cases, the parity protocol's error in every world, and every target-separated pair's information and posterior-floor constraints for `m=2,3,4`.

## Literature and novelty boundary

Noisy parity computation is classical. Feige, Raghavan, Peleg and Upfal, **Computing with Noisy Information**, *SIAM Journal on Computing* 23(5), 1001–1018 (1994), DOI [10.1137/S0097539791195877](https://doi.org/10.1137/S0097539791195877), studies noisy decision trees and gives parity query-complexity bounds. Its primary paper is available at [this university-hosted PDF](https://cadmo.ethz.ch/education/lectures/HS18/SAADS/papers/computing_noisy_information.pdf). Repeated noisy primitive queries and asymptotic query complexity differ from the present once-per-source tariffs and optional exact target query. Bibliography key `fcqFeige1994` is supplied by the related-work revision.

Task-relevant equivalence/decision-region acquisition, noisy paid tests, policy nonanticipativity, posterior Bayes-risk lower bounds and convex mixtures are also established. The result therefore claims only this explicit exact finite tariff frontier and the specified fixed-confidence relaxation separation. A literature search cannot establish priority by non-discovery; no “first” claim is made. The broad possibility that pairwise tests miss composite uncertainty is not presented as a new principle.

The general certified controller does not inherit optimality from this special class. In particular, the constructive full-source parity protocol is a joint nonlinear decoder and need not lie in that controller's single-source affine terminal library. The theorem is an exact attainable benchmark and a strengthened negative result for a declared relaxation. It does not establish scalability of exhaustive history enumeration, superiority on real data, robustness to arbitrary channel misspecification, or an approximation ratio for the larger controller. The separate per-world guarantee averages over the policy's initial randomization and fresh responses; it is not a conditional-on-selected-protocol guarantee.

The manuscript and proof were independently checked by the root and related-work reviewers. Their corrections—label-column orientation, the weak-cost condition, and the scalar-radius connection—are included. Passing the verification checks establishes consistency with the theorem on the checked cases, not historical novelty or journal sufficiency.
