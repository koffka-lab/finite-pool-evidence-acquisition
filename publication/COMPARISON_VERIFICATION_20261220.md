# Verification of the 20 December 2026 comparison

[Article](../comparison/paper/manuscript.pdf) · [Supplement](../comparison/paper/supplement.pdf) · [Editable sources](../comparison/paper/KAIS_sources.zip) · [Detailed results](../comparison/extension/RESULTS.md) · [CPU commands](../comparison/extension/README.md)

This report covers the [scientific files at a1f938b](https://github.com/koffka-lab/finite-pool-evidence-acquisition/tree/a1f938ba35b2b005ec886e75aac1ab5f5d8687b7/comparison). The original December 9 release remains available separately.

## Evidence for each revision

| Question | Where to check | Main result |
|---|---|---|
| How competitive is a sharper trusted-only bound? | Article pp. 19–24 and supplement Table S5 | A price-sensitive gold rule spent less than the historical controller in five of six cells at radius 0.10. Applying the centered bound to both rules changes this comparison. |
| Does the audit ranking or the stopping rule explain the savings? | Article Table 3 and supplement Tables S3–S4 | Adaptive stopping saved 8.58% and 4.84% relative to fixed counts at radius 0.10 and the 25% cap. The difference from the EffECXtive ranking was zero on coarse tasks and inconclusive on fine tasks. |
| Did each method have to respect its allowance? | Article Table 5 and supplement Tables S7–S8 | All 128 centered projections fit their client limits. The dictionary pilot had smaller coordinate errors and spent more. |
| Do the incident comparisons persist across orders and follow-up schedules? | Article Table 6 and supplement Tables S9–S11 | Across 64 new orders finite-population Cross-PPI led numerically on rate estimates. Uncertainty sampling made the fewest decision errors at every cap. One final look returned more certificates and cost more. |
| What happens with held-out data and imperfect channels? | Article Table 4 and supplement Table S6 | The cheapest policy changed when historical labels were charged. The calibration guarantee depends on the source model. Shared batch effects caused seven adaptive misses in 64 draws. |
| Which result is optimal? | Article Theorem 1, Proposition 3 and Corollary 3, pp. 13–17 | The exact cost result concerns the masked finite class. The controller is evaluated on cost, coverage of requests and errors. Prediction and preference studies are secondary analyses in the supplement. |

## Checks performed

* Ran the six new panels on CPU and replayed their scientific outputs in separate directories. The history, matrix, real, scalar, est and label checks all matched. The new tests passed in each group, with 16 matrix, five image, five scalar, five rate and four classification tests.
* Replayed the earlier comparisons from the archived events and passed all 39 tests, giving 74 tests across the two workflows. The earlier comparison replay checked all 110 compressed event files and independently reproduced earlier summaries. Historical studies retain the original acquisitions and timings. This check did not reacquire the entire December 9 release.
* Verified the 405 entries in the comparison manifest. The manifest itself is the 406th file. All 406 Git blob IDs matched the local versions. A separate GitHub read-back matched the two PDFs, editable ZIP, manifest, scorecard, and six selected scientific files byte for byte.
* The count-relaxation tests checked 16,870 ordered KL constraints and found a maximum absolute objective difference of 2.23 × 10⁻¹⁵ or less. These finite calculations check the implementation. The article provides the mathematical argument.
* Built the two documents twice in clean temporary directories. The builds produced identical PDFs and source ZIPs. The 36-page article and 115-page supplement have 41 and 25 numbered references respectively. The build found no unresolved references, duplicate destinations, overfull boxes or missing characters.
* Checked 152 numerical entries across Tables 3–6 both in the editable modular files and in the submission ZIP against the result tables. Repeat this last check at the repository root with the command below.

~~~sh
python -B publication/verify_comparison.py
~~~

## SHA-256 digests

| File | SHA-256 |
|---|---|
| comparison/MANIFEST.sha256 | 07d1f9fad70cfac2d69e7c9ba3a93ac300f760d5f342f7fa5a4132e49b5edac7 |
| comparison/paper/manuscript.pdf | da359c9154686c4c8349ec4e3f81856d57c5dac478127886e70f47c5c41a08a0 |
| comparison/paper/supplement.pdf | 38212e9b5cf779f7a00a397ada9eae476cae0d68bf28caf946d539abca71ac22 |
| comparison/paper/KAIS_sources.zip | cedd5950ac230ffa46e0b9d20f35475765d90adab6840b6a0d3c2758da6a11c1 |

The comparisons are conditional on the listed datasets and prices. The 64 orders reuse 146 incidents. The image study holds out individual rows, with no separation by writer. The [five-venue comparisons](../comparison/literature/SOURCES.md) adapt published mechanisms to these tasks and do not reproduce entire external systems on their native benchmarks.
