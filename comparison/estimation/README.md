# Budgeted estimation of a scalar finite-pool mean

These implementations estimate one scalar population mean from paid entries of a fixed response table. They support both the incident replay and projected synthetic experiments. The experiments compare point errors and realized bills. A scalar point estimate does not by itself certify the original matrix-valued moment at a requested radius.

## Interface

Each of `multippi`, `amppi` and `ppat` in [methods.py](methods.py) accepts `(X, buy, costs, budget, pilot, seed)` and returns a Python float and a dictionary of diagnostics. The driver supplies public covariates, an array of positive per-source prices, the total hard cap, distinct pilot indices and a deterministic seed. The only observation interface is `buy(rows, sources)`, returning the rectangular block of purchased entries. Source zero supplies the target, and all other sources provide scalar proxies. Responses remain fixed per row and source. Each row has equal weight in the mean. Drivers can apply known weight factors to their scalar scores before acquisition.

All methods purchase the complete pilot and deduct its price. Let the original population size be $N$, pilot set $P$, remaining pool size $n=N-|P|$, and remaining budget $B$. A deployment estimate $T$ of the mean of the remaining pool enters the final estimate as

$$
\widehat\theta = \frac{\sum_{i\in P} y_i + nT}{N}.
$$

The pilot contributes its actual target subtotal exactly. It is excluded from deployment. Thus pilot tuning is separate from estimation on the remaining rows. Policy code does not see unknown target or proxy values until purchase. Each implementation checks affordability of its mandatory pilot, deployment proxy minimum and at least one deployment target before buying. The reported uncertainty across experiments should be interpreted in light of the driver's sampling design. None of the methods assigns a finite-sample error certificate to its point output.

## MultiPPI

[Cowen-Breen et al., ICLR 2026, Sections 4.1–4.2, equations 5–7](https://proceedings.iclr.cc/paper_files/paper/2026/file/d79ead018586772763ee1e486bd12b3a-Paper-Conference.pdf) define a collection of sampling patterns, each identifying the sources queried on the same row. Here every nonempty pattern is eligible, including target-only, proxy-only, and all joint patterns. Four sources give 15 choices and five give 31. The cost of each pattern is the sum of its column prices.

The pilot sample covariance receives 5% shrinkage toward a spherical covariance with the same average diagonal, floored at $10^{-10}$ for constant data. For each pattern $I$, let $A_I$ be its inverse principal covariance embedded in the full coordinates. The continuous design minimizes

$$
e_0^\top \left(\sum_I n_I A_I\right)^{\dagger} e_0
\quad\text{subject to}\quad
n_I\geq 0,\quad \sum_I n_I c_I\leq B,\quad \sum_I n_I\leq n.
$$

The target must be observed by at least one active pattern. The implementation solves for row fractions with SLSQP and an analytic gradient. A small diagonal stabilization of $10^{-9}$ is used during continuous optimization on the normalized scale. After projecting small constraint violations and flooring the counts, the algorithm fills remaining capacity by approximate variance reduction per unit price. If flooring loses all target measurements it restarts with one target. The rounded design is checked against target-only sampling under the same pilot and cap. The estimator recomputes its generalized least-squares weights without the optimization stabilization at the selected integer counts. It checks that the embedded coefficient vectors sum to $e_0$. The returned dictionary records the solver exit status, coefficient error and counts indexed by decimal bit masks, with the target as bit zero. A nonzero solver status identifies an approximate candidate requiring explicit reporting. No global integer optimum is assumed.

Each pattern receives disjoint rows from one random permutation of the remaining population. This extends the paper's independent sampling formulation to a finite table with a cap on distinct rows. For a finite-population covariance $C$ normalized by $n-1$, the variance of the weighted sum of group means for disjoint simple random groups is

$$
\sum_{I:n_I>0}\frac{\lambda_I^\top C_{II}\lambda_I}{n_I}
-\frac{e_0^\top C e_0}{n}.
$$

This follows because the covariance across two different groups is the corresponding block of $-C/n$ and the embedded coefficients sum to $e_0$. The correction is constant over such designs. Covariance estimates influence efficiency, while random partitioning and the coefficient constraint preserve conditional unbiasedness. The paper's practical example starts with an existing labeled bank. Here the experiment prices the bank and allows further target queries in any pattern.

## AM-PPI

[Brawand et al., 2026, version 2, Algorithms 1–2 and equations 1, 5–9](https://arxiv.org/pdf/2605.08429v2) combine subset routing with residual-based sampling. We enumerate all nonempty proxy subsets. Their initial weights come from centered least squares and their updates use all pilot rows weighted by $1/\pi_I-1$, following the practical calibration algorithm. The fits add a ridge of $10^{-4}$ times the larger of the average Gram diagonal and pilot size times the target second moment, with a scale floor. If all calibration weights vanish, that subset retains the previous coefficients. A positive kernel smoother regresses squared residuals on public features and floors predictions at $10^{-6}$ times the target scale. It uses standardized squared distances and an exponential kernel with the median positive squared distance as its scale. At most ten sweeps are used. Iteration stops if relative drift is under $10^{-5}$ or ceases to improve.

For every trial multiplier $t$, the method computes each clipped probability $\pi_I=\min(1,\sqrt{r_I/(t c_0)})$, then selects the subset minimizing $r_I(1/\pi_I-1)+t(c_I+c_0\pi_I)$. Here $t$ absorbs the sample-size factor and $r_I$ is the fitted residual second moment. Bisection retains the affordable endpoint. The final routing step uses the deployment covariates and pilot-fitted models. Decimal route masks use bit zero for the first proxy.

The paper uses an expected deployment budget with independent Bernoulli sampling. In this implementation the full pilot is charged, and a realized spending cap applies. After routing, the affordable target count is floored and the square-root inclusion probabilities rescaled with clipping to sum to this integer. If the provisional route cannot fund one target, the algorithm uses the cheapest route. Random-order systematic sampling then draws the prescribed count using a uniform start. Each inclusion indicator has its assigned marginal probability and the inverse-probability correction of equation 1 remains conditionally unbiased. The design introduces dependence, so the published independent-sampling confidence interval is not used.

## Prediction-Powered Active Testing

[Ashouritaklimi et al., 2026, equations 5, 9, 13 and 14](https://arxiv.org/abs/2607.08347) use centered proxy losses as control variates with sequential sampling without replacement. We use the scalar target as the per-row quantity and purchase the least expensive proxy on every remaining row. This cost reduces the number $M$ of target acquisitions before sampling begins. The control variate is half the proxy deviation from its remaining-pool mean, which uses the paper's conservative fixed coefficient $1/2$.

Pilot observations initialize a positive kernel surrogate over public features and the purchased proxy. After each acquisition, the surrogate adds the new target to its first and second moment estimates. The proposal is proportional to the surrogate root mean squared residual, mixed with 5% uniform mass. At one-based step $m$ with realized draw probability $q_m$, the selected residual receives the LURE multiplier

$$
V_m = 1 + \frac{n-M}{n-m}\left(\frac{1}{(n-m+1)q_m}-1\right).
$$

A census uses unit weights. The mean of these weighted residuals estimates the remaining population mean because the proxy deviation sums to zero. Sampling is adaptive, but the number of draws is fixed before observing deployment targets. The implementation reports the observed weight range and retains raw estimates, including any outside the observed target range.

## Checks

Run from this directory with Python, NumPy and SciPy in the study environment.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python test_methods.py
```

[Seven checks](test_methods.py) cover the closed-form diagonal design, independent block GLS reconstruction, brute-force subset routing, exact systematic inclusion probabilities, exact expectation across all adaptive paths in a small PPAT example, the paid interface under constant and variable inputs with four and five columns, and refusal before purchases if the minimum is infeasible. The interface test changes every unqueried response and requires identical decisions and output on replay. [Recorded check output](TEST_RESULTS.txt) includes the measured test runtime.
