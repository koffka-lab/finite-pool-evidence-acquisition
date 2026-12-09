# Matched calibration stopping: complete confirmation results

All six declared cells and both selected policies are retained. The two policies differ in calibration stopping; the fixed arm is development selected and is not claimed globally optimal. Both use the same original audit-ranking rule and certified terminal library. This experiment is separate from the exact finite-policy theoretical frontier.

| Task | Radius | Fixed count/client | Returns adaptive/fixed | Both | Adaptive only | Fixed only | Neither | Actual cost % census adaptive/fixed | Conditional fixed−adaptive cost pp (simultaneous 95%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| coarse | 0.05 | 48 | 24/16 | 16 | 8 | 0 | 40 | 7.168/4.546 | 0.055 [0.049, 0.062] |
| coarse | 0.10 | 64 | 64/64 | 64 | 0 | 0 | 0 | 9.866/9.957 | 0.091 [0.089, 0.094] |
| coarse | 0.20 | 64 | 64/64 | 64 | 0 | 0 | 0 | 1.052/1.144 | 0.093 [0.090, 0.095] |
| fine | 0.05 | 48 | 3/9 | 3 | 0 | 6 | 55 | 1.357/3.502 | -1.756 -- |
| fine | 0.10 | 64 | 64/64 | 64 | 0 | 0 | 0 | 12.390/12.572 | 0.183 [0.170, 0.196] |
| fine | 0.20 | 64 | 64/64 | 64 | 0 | 0 | 0 | 4.759/4.945 | 0.186 [0.172, 0.200] |

The cost intervals above condition on both methods returning a certificate. When return counts differ, the all-world cost means must not be read as a pure efficiency ranking. Exact pointwise return-rate and discordance uncertainty is in confirmation/summary.json and confirmation_outcomes.csv. The cap-penalized score was used only for development selection; it is not an acquisition-cost outcome.

Development used 176.400 summed world process CPU seconds and 102.930 summed driver wall seconds. Confirmation used 393.070 summed world process CPU seconds and 197.754 driver wall seconds. These include world setup, evaluation and saved records; policy-only confirmation CPU totals 384.184 seconds.

Frozen protocol SHA256: `b6120e5de13396e949ce6d754324de77a8b2dce2e74a739550b58abb74916149`. Development: 12 worlds, 648 policy executions. Confirmation: 64 new worlds, 768 policy executions. All paid records are retained in compressed form.

## Descriptive resource and mechanism decomposition

| Task | Radius | Relative tariff reduction | Audit reduction | CPU reduction | Joint worlds with changed production sources/tariffs |
|---|---:|---:|---:|---:|---:|
| coarse | 0.05 | Not a comparable all-world saving | 49.526% | 17.608% | 0/0 of 16 |
| coarse | 0.10 | 0.919% | 60.828% | 36.570% | 0/0 of 64 |
| coarse | 0.20 | 8.088% | 60.880% | 35.759% | 0/0 of 64 |
| fine | 0.05 | Not a comparable all-world saving | 41.028% | 16.488% | 3/3 of 3 |
| fine | 0.10 | 1.454% | 49.966% | 27.364% | 0/0 of 64 |
| fine | 0.20 | 3.761% | 48.854% | 26.324% | 0/0 of 64 |

At radii 0.10 and 0.20, both policies have identical production source choices and identical production tariffs in every paired world. Their tariff differences come entirely from calibration expenditure. This is a descriptive decomposition of saved acquisitions, with no new inference family. The strict-radius fine result changes production choices and favors the fixed arm on its three jointly successful worlds.
