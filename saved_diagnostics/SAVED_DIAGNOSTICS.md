# Saved OpenRCA2 diagnostics

Secondary diagnostics; frozen predictions and original selectors unchanged. Namespace criteria calculated per acquisition and averaged over the three seeds, not over pooled ensembles.

All maxima and sample standard deviations are taken across TEST namespaces within each acquisition seed, then the three values are averaged. These are descriptive preference outcomes, with no new significance claim.

## Held-out criterion changes

| Comparison | Mean CE gain / tie / loss | Worst-namespace CE | Namespace SD |
|---|---:|---:|---:|
| reference to guarded | 9 / 0 / 3 | 7 / 0 / 5 | 6 / 0 / 6 |
| reference to mcdm | 6 / 0 / 6 | 6 / 0 / 6 | 6 / 0 / 6 |
| guarded to mcdm | 2 / 3 / 7 | 2 / 3 / 7 | 6 / 3 / 3 |

## Recorded computation

| Phase / component | Fits | CPU seconds | Sum optimizer wall seconds |
|---|---:|---:|---:|
| final_refit/guarded_increment | 28 | 0.202249 | 0.203099 |
| final_refit/guarded_teacher | 7 | 0.038203 | 0.038219 |
| final_refit/mcdm_increment | 12 | 0.070287 | 0.070340 |
| final_refit/mcdm_teacher | 1 | 0.003887 | 0.003888 |
| final_refit/reference_base | 32 | 0.243606 | 0.243762 |
| final_refit/reference_fit | 4 | 0.020745 | 0.020759 |
| final_refit/reference_increment | 24 | 0.172756 | 0.173716 |
| final_refit/reference_literal_ppi | 8 | 0.050718 | 0.050732 |
| final_refit/reference_teacher | 32 | 0.164833 | 0.164906 |
| paid_CV/A_shared_reference_search | 21582 | 73.610095 | 73.676312 |
| paid_CV/B_PPI_reference | 1536 | 10.708590 | 10.717003 |
| paid_CV/B_directional_increment | 56436 | 436.770861 | 437.096106 |
| paid_CV/B_scalar_reference | 4608 | 31.534866 | 31.558600 |

CV total job wall sum: 692.070787 seconds. Non-solver remainder: 139.022767 seconds.

Recorded solver CPU and summed per-job elapsed time; not concurrent launch latency. Overhead is pooled, not attributed to individual families. Final fits deduplicated by selected recipe. No measured network deployment.

Stage A supplies the anchor and donor teacher choices shared by all selectors. The scalar and PPI rows complete the declared reference menu. Directional fitting is the incremental cost of both structured selectors; TOPSIS and minimum CE share those same fits. A standalone pipeline pays the full common label bank, while research execution shares banks across tasks. None of these counts is converted into a monetary price.

## Radius and selection diagnostics

Guarded structured selections: 28; maximum-radius selections: 28; exact reference fallbacks: 8.
The curves vary radius only, keeping the chosen base, teacher, direction, sign and output transform fixed. The exported deterministic displacement bound is increment norm divided by ridge; it is not the observed coefficient displacement or a selected-model prediction guarantee. Actual final coefficient displacements are evaluated separately.

The new minimum-worst-namespace comparator is explicitly post-evaluation. Its config selection reads only the saved TRAIN CV values. It cannot turn the already exposed TEST sample into fresh confirmation.
