# Continuous allocation sensitivity for MultiPPI

The first implementation optimized the variance directly in the space of pattern fractions. Its numerical optimizer sometimes stopped at an iteration bound or after a failed line search. All original runs remain in the comparison. This additional analysis fits the same sampling patterns through a low-dimensional dual problem and checks primal and dual feasibility separately. It was developed after inspecting numerical statuses and pilot inputs. It uses no final target error as an optimization criterion. The same covariance shrinkage, paid pilot, integer fill rule, generalized least-squares estimation and sampling interface as in [the primary study](README.md) apply.

## Bound for the continuous problem

Use the notation of [Cowen-Breen et al., ICLR 2026, equation 7](https://proceedings.iclr.cc/paper_files/paper/2026/file/d79ead018586772763ee1e486bd12b3a-Paper-Conference.pdf). Write $x_j$ for pattern $j$'s fraction of available rows and $d_j$ for its price times the number of available rows divided by the remaining budget. Feasible designs satisfy $x\ge 0$, $\sum x_j\le 1$ and $d^\top x\le 1$. Let $A_j$ be the embedded inverse covariance for pattern $j$. A common positive rescaling of these matrices improves numerical conditioning without changing the optimal allocation. The precision of a continuous allocation in the rescaled units is

$$
P(x)=\min_{w_0=1} w^\top M(x)w,\qquad M(x)=\sum_j x_j A_j.
$$

For any allocation observing the target, this is $1/(e_0^\top M(x)^\dagger e_0)$ by completing the square on the observed coordinates. The implementation evaluates the Schur complement of the active nuisance block. For any vector $w$ with $w_0=1$ and nonnegative multipliers $\alpha,\beta$ satisfying

$$
w^\top A_jw\le \alpha d_j+\beta\quad\text{for every } j,
$$

the maximum attainable precision over feasible fractions is at most $\alpha+\beta$. Indeed $P(x)$ cannot exceed the quadratic form evaluated at this particular $w$. Summing the pattern inequalities with weights $x_j$ and applying both constraints gives the bound.

The numerical objective minimizes $\alpha+\beta$ subject to the displayed inequalities. With five sources there are six free scalar variables, four nuisance coordinates and two resource prices. Each quadratic constraint is convex. SLSQP's inequality multipliers, corrected for per-constraint scaling, give candidate primal fractions. The implementation projects fractions onto the nonnegative orthant and scales them down if either budget would be exceeded. It clips the two dual prices to nonnegative values and adds any maximum positive constraint violation to $\beta$. Consequently the resulting $L=P(x)$ and $U=\alpha+\beta$ bracket the maximum continuous precision in exact arithmetic, even when solver status alone is inconclusive. The gap $U/L-1$ upper-bounds the relative excess variance in the original continuous allocation objective before the finite-population correction. This is a floating-point check, with no interval-arithmetic guarantee.

## Numerical criteria and interpretation

The first solve divides constraints by $d_j$. If it does not return success with gap in $[-10^{-9},10^{-7}]$, the implementation retries equivalent scalings using $1+d_j$, the larger of one and the target diagonal of $A_j$, the larger of one and $d_j$, and finally unit scale. It prioritizes feasibility within the stated tolerance, then solver success and the smallest absolute gap. The public diagnostics report the solver status, number of attempts, relative continuous gap and whether the gap falls in $[-10^{-9},10^{-6}]$. The small negative tolerance accommodates roundoff.

This test applies to the continuous problem at the fitted covariance. Integer rounding, pilot generalization, realized estimation loss and statistical coverage require separate evaluation. A small optimization gap on its own establishes none of these.

## Verification

Run from this directory with the study environment and SciPy 1.17.0. The implementation requires access to the SLSQP inequality multipliers.

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python test_validated.py

[Independent tests](test_validated.py) compare against exact diagonal and correlated two-source optima. Fifty further constructed designs check continuous feasibility, recorded hard budgets and the independent information-matrix upper bound on realized integer precision. [Recorded test output](VALIDATED_TESTS.txt) is included.
