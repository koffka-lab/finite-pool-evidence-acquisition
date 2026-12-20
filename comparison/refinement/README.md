# Exact solution of the masked-channel count relaxation

[proposition.tex](proposition.tex) contains a separate analytical result for the
program in the main text. It also characterizes strict gaps and the regimes
where the ratio diverges. The hypotheses include a uniform prior on all
transformed binary strings, independent binary-symmetric errors, one weak
call per coordinate, one exact label, a horizon of at least all calls, and
enough budget to buy all actions. The result concerns the specified count
program. It gives no optimality guarantee for the larger controller.

## Reproduce from the repository root

Use the pinned scientific dependencies in the project; Matplotlib 3.10.8
is needed to rebuild the vector figure. Use fresh output paths.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python comparison/refinement/verify.py --output /tmp/pairwise-checks
python comparison/refinement/render.py --output /tmp/frontier.pdf
```

## What was checked

- [checks.csv](results/checks.csv) retains every verification row. The 60
  original frontier rows, 12 fixed-confidence rows and six illustration
  rows are taken from the archived grids, including repeated settings.
  Their four input files are checked against the original manifest.
  The archived full-history objective in the last column is read from the
  existing results and checked against the analytical attainable value.
- The 80 additional rows use four unequal error profiles of sizes two to
  five. Each profile crosses five error allowances with four tariff
  scales. The grid includes the exact cost thresholds for the attainable
  policy and the relaxation, as well as the error thresholds at the
  maximum source noise and the full parity error. The new optimization
  solves the count program by bounding it from below and above.
- For each ordered world pair differing in target, all partially observed
  weak outcome vectors are enumerated using rational likelihoods. The
  order can be dropped because common policy probabilities cancel and weak
  outcomes are conditionally independent. This gives the pairwise floors
  independently of the closed form.
- The lower bound is the optimum of a SciPy HiGHS linear program after
  dropping only the KL inequalities. Counts and gold probabilities remain
  separate for every world. The program includes all ordered total-variation
  constraints, unordered pair floors, variable caps, horizon and budget.
  Every grid point uses the smallest full-budget value G plus the sum of
  the weak costs.
- The upper bound uses the analytical witness. Its non-KL constraints and
  value are checked with rational arithmetic. Both directions of each
  KL constraint are evaluated directly from Bernoulli probabilities.
  Agreement to the prescribed absolute tolerance checks the closed form.
  [summary.json](results/summary.json) reports maximum discrepancies,
  software versions and input hashes.
- 134 rows have error tolerance strictly between zero and one half. The
  other 24 check the continuous endpoint extension. At zero error the pair
  floors force gold with probability one, with binary KL of zero against
  zero equal to zero. At error one half every count can be zero.

[frontier.pdf](frontier.pdf) plots the analytical values for two sources
with noise one tenth each and gold tariff ten. The right panel uses the
exact relaxed cost, which is the smaller of total weak tariff and eight.

These checks are numerical consistency tests. The proof establishes the
result throughout the parameter class.

## Purchase plans and strict gaps

Run `python -B verify_gaps.py` from this directory. The standard-library verifier enumerates the 16 and eight signatures of the two approximate tasks in the [analytic proof](../paper/strict_gaps.tex). Exact rational arithmetic also checks the common purchase construction for all 158 archived parameter rows. Allowing the terminal decision to depend on a specified pair is essential to that construction.
