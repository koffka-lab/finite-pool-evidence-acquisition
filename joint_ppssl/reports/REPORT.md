# Jointly selected PP-SSL: independent synthetic confirmation

All eight conditions and all 80 independent worlds (8801–8880) are retained. Differences below are candidate minus reference; negative values favor the candidate. Original candidate/gold policies and the historical 7801–7880 study remain unchanged.

Primary mean CE gains: 16/16. Primary assigned-cost gains: 16/16. Approximate simultaneous support for both: 16/16. The 32-coordinate critical value is 2.953909.

## Joint development selection

Every specified acquisition tuple was crossed with all five mixture multipliers and all eleven checkpoints before selection. The 18 tuples comprise all four sources with pilots 8/16 and ratios 1/4, plus source0/source1 with pilot4 and ratio2. The grid contains 7,920 condition-specific full recipes, scored over the same eight development worlds.

| Condition | Source | Pilot | Ratio | Multiplier | Updates | Development CE |
|---|---:|---:|---:|---:|---:|---:|
| s0p3_coarse_b0p05 | 0 | 16 | 1 | 1 | 75 | 0.594905 |
| s0p3_coarse_b0p1 | 0 | 16 | 1 | 1 | 150 | 0.561664 |
| s0p3_fine_b0p05 | 0 | 8 | 1 | 1.5 | 600 | 0.372143 |
| s0p3_fine_b0p1 | 0 | 16 | 1 | 1 | 600 | 0.308448 |
| s0p5_coarse_b0p05 | 0 | 8 | 1 | 1 | 20 | 0.997491 |
| s0p5_coarse_b0p1 | 0 | 4 | 2 | 1 | 40 | 0.963118 |
| s0p5_fine_b0p05 | 0 | 16 | 1 | 1 | 40 | 1.299814 |
| s0p5_fine_b0p1 | 1 | 16 | 1 | 1 | 75 | 1.186747 |

## Complete primary results

| Condition | Reference | Candidate CE | Reference CE | CE difference | Simultaneous 95% interval | Relative CE improvement | J difference | Simultaneous 95% interval |
|---|---|---:|---:|---:|---|---:|---:|---|
| s0p3_coarse_b0p05 | empirical_gold | 0.557843 | 0.578026 | -0.020183 | [-0.027475, -0.012891] | +3.492% | -1539.118 | [-1769.359, -1308.878] |
| s0p3_coarse_b0p05 | joint_PPSSL | 0.557843 | 0.578766 | -0.020922 | [-0.027941, -0.013904] | +3.615% | -1616.924 | [-1848.670, -1385.179] |
| s0p3_coarse_b0p1 | empirical_gold | 0.528412 | 0.544854 | -0.016443 | [-0.020756, -0.012129] | +3.018% | -8565.425 | [-10197.737, -6933.112] |
| s0p3_coarse_b0p1 | joint_PPSSL | 0.528412 | 0.547123 | -0.018712 | [-0.022610, -0.014814] | +3.420% | -8724.532 | [-10359.646, -7089.419] |
| s0p3_fine_b0p05 | empirical_gold | 0.340076 | 0.371644 | -0.031568 | [-0.038873, -0.024263] | +8.494% | -374.787 | [-393.427, -356.147] |
| s0p3_fine_b0p05 | joint_PPSSL | 0.340076 | 0.380500 | -0.040425 | [-0.049493, -0.031356] | +10.624% | -476.512 | [-497.719, -455.306] |
| s0p3_fine_b0p1 | empirical_gold | 0.292098 | 0.310771 | -0.018672 | [-0.023891, -0.013453] | +6.008% | -305.187 | [-322.760, -287.614] |
| s0p3_fine_b0p1 | joint_PPSSL | 0.292098 | 0.315457 | -0.023359 | [-0.028445, -0.018273] | +7.405% | -479.077 | [-501.548, -456.606] |
| s0p5_coarse_b0p05 | empirical_gold | 0.948278 | 0.985888 | -0.037610 | [-0.043371, -0.031850] | +3.815% | -1537.934 | [-1768.913, -1306.955] |
| s0p5_coarse_b0p05 | joint_PPSSL | 0.948278 | 0.979267 | -0.030989 | [-0.035455, -0.026523] | +3.165% | -1615.283 | [-1847.735, -1382.831] |
| s0p5_coarse_b0p1 | empirical_gold | 0.927069 | 0.949639 | -0.022570 | [-0.025724, -0.019416] | +2.377% | -8671.251 | [-10310.007, -7032.495] |
| s0p5_coarse_b0p1 | joint_PPSSL | 0.927069 | 0.951416 | -0.024347 | [-0.027565, -0.021129] | +2.559% | -8829.170 | [-10470.570, -7187.770] |
| s0p5_fine_b0p05 | empirical_gold | 1.219132 | 1.293909 | -0.074776 | [-0.084447, -0.065106] | +5.779% | -360.725 | [-376.853, -344.597] |
| s0p5_fine_b0p05 | joint_PPSSL | 1.219132 | 1.296855 | -0.077723 | [-0.085925, -0.069520] | +5.993% | -438.817 | [-458.011, -419.624] |
| s0p5_fine_b0p1 | empirical_gold | 1.146981 | 1.178427 | -0.031446 | [-0.039363, -0.023529] | +2.668% | -371.298 | [-392.872, -349.724] |
| s0p5_fine_b0p1 | joint_PPSSL | 1.146981 | 1.187955 | -0.040975 | [-0.047990, -0.033959] | +3.449% | -522.904 | [-549.455, -496.353] |

## Same-bank pilot-mixture comparison

Mean CE gains occur in 8/8 conditions, with separate simultaneous support in 8/8. The eight-coordinate critical value is 2.661663. These comparisons preserve acquired evidence, paid-label contributions and the selected checkpoint, and remove only the additional uniform-pilot mixture. Both use the same prescribed Gram-based step rule; the numerical step is recomputed for the resulting operator. The zero-mixture recipe is not separately retuned, so this is a local component comparison rather than a comparison against an optimal zero-mixture policy.

| Condition | Candidate CE | Zero-mixture CE | Difference | Simultaneous 95% interval |
|---|---:|---:|---:|---|
| s0p3_coarse_b0p05 | 0.557843 | 0.569705 | -0.011861 | [-0.014037, -0.009686] |
| s0p3_coarse_b0p1 | 0.528412 | 0.530317 | -0.001905 | [-0.002366, -0.001445] |
| s0p3_fine_b0p05 | 0.340076 | 0.359475 | -0.019400 | [-0.022842, -0.015957] |
| s0p3_fine_b0p1 | 0.292098 | 0.295500 | -0.003402 | [-0.004153, -0.002651] |
| s0p5_coarse_b0p05 | 0.948278 | 0.953589 | -0.005310 | [-0.006741, -0.003879] |
| s0p5_coarse_b0p1 | 0.927069 | 0.928374 | -0.001305 | [-0.001763, -0.000847] |
| s0p5_fine_b0p05 | 1.219132 | 1.252210 | -0.033077 | [-0.035982, -0.030173] |
| s0p5_fine_b0p1 | 1.146981 | 1.153280 | -0.006299 | [-0.007456, -0.005142] |

## Resources and interpretation

Raw per-policy and per-world resources are retained separately from J = tariff +10 CPU seconds +10^-6 logical bytes. Acquisition clocks are counted once physically for a shared candidate bank, and included in both hypothetical standalone policy costs. World construction, scoring, serialization and driver orchestration are outside the method clock. The resource sensitivity file retains all fifteen declared conversions. These conversions are experimental accounting scenarios, not market prices.

Development selection consumes its own research computation; confirmation policy costs do not hide that workload. Complete driver, acquisition and continuation records are in the manifests. Correlated clients, checkpoints and feature-noise conditions are never substituted for independent worlds. Neither the comparative results nor the pilot-mixture ablation supplies a certified moment radius or adaptive-iterate unbiasedness claim.
