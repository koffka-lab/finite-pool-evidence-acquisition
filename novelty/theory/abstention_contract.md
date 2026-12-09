# Formal return and abstention contract

The executable procedure can fail to find an affordable certified plan. This must be distinguished from the ideal always-returning policy problem and from global infeasibility.

For each requested output `e`, define `R_e=1` if an estimate and radius are returned, and `R_e=0` if the controller explicitly abstains. On every path, require the cumulative paid tariff `D_e <= B_e`; whenever `R_e=1`, require `r_e <= epsilon_e`. Under each admissible fixed-label/channel world `theta`, the simultaneous statistical contract is

```text
P_theta(exists e: R_e=1 and ||Mhat_e - M(theta)||_F > r_e)
    <= delta_Q + sum_m delta_M,m.
```

The index `m` counts newly constructed moment estimates, including any that may later be retained or selected. The good channel event covers every relevant paid confidence state, and each fresh production plan is frozen before its production observations. Conditional production bounds and a union bound then control the displayed erroneous-return event. Reusing a previously certified estimate for the same target reuses the same good event and spends no new error allowance.

For the implemented two-epoch channel procedure, the declared allowance is `0.01 + 0.02 + 0.02 = 0.05` for each fixed policy/task/radius run. Pure gold uses no channel allowance and receives `0.025` per fresh moment. These are simultaneous erroneous-return bounds across the declared run, not guarantees that the procedure returns a result with probability `0.95`.

The bound does not imply `P(error | returned) <= 0.05`. In general it only implies `P(error | returned) <= alpha / P(returned)` for a single return event of positive probability, where `alpha` is the relevant unconditional error allowance. Nor does it prove a positive availability rate: an always-abstaining policy satisfies the erroneous-return inequality. Certification frequency, expenditure, and any accuracy assessment therefore have to be reported separately. Comparisons conditional on both procedures returning must be labeled as such.

The ideal mathematical problem may retain the always-returning requirement and its worldwise error constraints. The executable controller is a partial solver of that ideal problem. A status meaning “no affordable certifying plan found in this declared library” does not prove that no legal policy can satisfy the target and budget.

If an abstention-aware cost optimization were introduced instead, it would need an explicit availability requirement such as `P_theta(R=1) >= 1-beta` for every admissible world, or another stated objective valuing returns. Minimizing expected spend subject only to erroneous-return control is degenerate because immediate abstention costs zero. The implemented study does not prove such an availability constraint, so it should not silently replace the ideal problem with that stronger claim.

The current `manuscript/revision_fixed_target.tex` paragraph titled “Return and abstention in the executable policy,” equation `eq:returned-certificate-contract`, has already incorporated the recommended repair and is mathematically adequate. The method introduction now points to that contract and states that return rate is measured separately. No further change to those files was made by this agent.
