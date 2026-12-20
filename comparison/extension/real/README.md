# Held-out optical digit records and stress experiments

[Methods and results](section.tex) accompany [the design](design.json),
[all 54 cells](results/cells.csv) and [36 paired comparisons](results/paired.csv).
The design and split were specified locally before running requests. This
exploratory extension is not an external preregistration. Historical pilot
ratings were examined to set the rates. No previously analyzed incident panel
enters the experiment.

## Data and costs

E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
UCI Machine Learning Repository (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The offline copy supplied by scikit-learn contains 1,797 images from the
original test partition. This study permutes and repartitions those rows,
rescales the public pixels, and simulates paid queries. The ledgers include
purchased ground-truth labels derived from this dataset. No images need to be
downloaded. Every pixel vector is distinct. Writers may overlap across splits.

The primary recorded-data task concerns a 10 by 64 finite-pool moment.
The two clients hold 640 records each. All labels and the historical nearest
neighbors are private to the evidence service and evaluator. Under `learned`
the source draws a label from historical neighbors without consulting the
evaluation label, then applies replacement noise and an unknown client code.
The pilot offers a working symmetric approximation, without an assurance of
conditional correctness. The matched and stress controls use genuine
features and labels with simulated responses. Price changes are known before
calibration. For the learned and stress conditions, a weak-source radius is
nominal only. All channel assumptions hold by construction for `matched`.

The online census costs 51,200 units. A separate historical charge of
20,680 units values 317 training and 200 pilot labels at 40 each, paid once.
Columns ending in `pct` in the cell table are percentages of the online
census. Only `incl_history_pct` adds that historical charge to the two
learned-source arms. Pure gold needs no historical records. Other costs are
simulated tariffs for new calls only. Caps apply to the online bill.
`tariff_pct` averages all requests including failures. `mean_error`,
`max_error`, counts of wrong-code requests and source block totals concern
returns. Source -1 denotes gold, 0 the family report and 1 through 3 the full
reports. For a failed request, the individual CSV still records the proposed
production counts and sources, with zero production expenditure. An empty
error field denotes an abstention.

The 64 paired draws resample codes, acquisition and response randomness with
the same train, pilot and evaluation records. Neither seed replication nor
reuse of a gold control across cells supplies new independent corpora.
Miss intervals in the cell table are pointwise two-sided exact binomial
intervals for the event of returning with error above 0.10 per draw. The
paired table computes the comparator bill minus the adaptive bill on joint
returns in census percentage points, its sample standard deviation divided by
the square root of the joint count, and the difference as a percentage of
the comparator mean. These descriptive differences do not establish savings
at a valid risk level when the working channel model fails.

## Reproduction

Use CPU Python 3.12.16 and [the pinned packages](../../requirements.txt).
From this directory, choose output paths which do not already exist.

```sh
python -B -m unittest -v test_digits.py
python -B verify.py native centered
python -B analyse.py rebuilt
diff -r results rebuilt
```

The verifier checks the archived request summaries against each ledger and
reconstructs paid counts, amounts, true labels, call and repeat indices,
likelihood supports, correction identities, residual simple random samples,
reported radius calculations, returned matrices and their errors. It uses
recorded weak outputs. Fresh execution below regenerates those outputs too.

```sh
python -B digits.py native replay/native --fast-native
python -B digits.py centered replay/centered
python -B analyse.py --source replay replay/results
diff -r results replay/results
diff -r native replay/native
diff -r centered replay/centered
```

Omit `--fast-native` to use the original controller and fixed-budget planner
directly. This slower mode and the vectorized planner produced byte-identical
native ledgers and summaries across all 1,728 requests in this environment.
The centered runs use the common matrix planner with a centered local solver
and the global gold terminal option. Both versions preserve the original
epoch-zero confidence funding and audit limits. The input hashes and package
versions are in each `run.json`. The gzip archives omit timing information.
Floating point arithmetic and compressed bytes can depend on platform and
library version.
