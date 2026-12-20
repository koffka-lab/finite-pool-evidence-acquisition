# Selective labeling and pool-based acquisition

These experiments ask how two published selection policies behave with the same
incident pool, access prices and total spending limit. Both are **task
adaptations**. Their outputs are binary classifications and disposition records.
Neither supplies a finite-population error certificate for a task moment.

## Access and scoring

Both functions accept `(X, buy, costs, budget, pilot, seed)`. Rows of `X` are
public covariates. The first evidence column is the trusted binary label. The
remaining columns are probabilities for class one. The functions receive pilot
indices only and buy those gold labels before fitting. Calls return only paid
cells. The wrapper rejects duplicate purchases, nonbinary gold, invalid receipts
and spending above the cap. No unpurchased gold enters a selection decision.

Every row receives exactly one disposition.

- `gold_indices` received trusted labels, including pilot and verification.
- `accepted_indices` received accepted automatic labels.
- `abstained_indices` remained unresolved by the selective rule. The separate
  full-pool classification output completes those cases with the fallback
  described below. Completion does not change their abstention status.

On a labeled evaluation pool, compute the error fraction among automatic
acceptances only when the set is nonempty. Report abstentions and bought labels
separately. Full-pool error includes exact purchased labels, so a policy that
buys more labels has fewer opportunities for error. Error over unbought cases
also depends on which cases each policy buys. Both are descriptive under this
design. For CALM-TS, the natural gate denominator excludes calibration cases
and includes subsequent verification cases. For both methods one can also
report accepted and unresolved counts divided by the entire pool. Actual
spending may be below the ceiling.

## CALM-TS

The source is [Xiao, Li and Huang, KDD 2026](https://doi.org/10.1145/3770855.3817859),
sections 3.2–3.4 and Algorithm 1, together with the authors'
[released implementation](https://github.com/qqyjx/CALM-TS/blob/main/experiments/lib/calm_ts_core.py)
at Git blob `42b0cbcdc8b73b58a5eb873424d3d221198fa905`. The original task
uses time-series summaries and multiple prompted language-model calls. Here
the paid incident predictors supply the views. The experiment measures this
gate and verification policy with precomputed views. It incurs the declared
view prices and performs no remote model inference. It does not reproduce
language-model prompts, raw-window segmentation or token pricing.

1. Purchase as many complete views as affordable in ascending price order,
   reserving a trusted verification slot when possible. If fewer than two
   views fit, spend the remaining gold slots on a uniform draw and complete
   unresolved cases with the purchased majority. The fallback is recorded.
2. Allocate half of the remaining integer gold capacity, rounded down, to
   a random extension of the initial calibration set. All other gold capacity
   is available for verification. Convert each probability to a hard vote and
   top-class confidence. Use plurality with ties going to the lower class.
3. The reference code computes six disagreement features. These are maximum
   vote share, vote entropy, mean and standard deviation of top confidence,
   unanimity, and agreement of the median vote with the first view. Fit a
   degree-two logistic classifier for vote correctness using the released
   implementation's regularization setting `C=1`. Use the paper's five-fold
   out-of-fold calibration scores, reducing the number of folds for fewer
   than five cases. A single-class training fold uses the Laplace-smoothed
   proportion correct. The full calibration fit scores the remaining pool.
4. Use the 95th percentile of out-of-fold correctness probabilities among
   mistaken votes, corresponding to nominal alpha 0.05. As in the public
   implementation, fewer than ten calibration mistakes closes the gate.
   This small-sample safeguard can leave many cases unresolved. In the
   ordinary branch accept scores at or above the threshold. Sort rejected
   rows by decreasing expected correction per unit gold cost and purchase as
   many as affordable. The verification price and utility weight are constant.
5. Unverified rejections receive a forced class only for completion metrics,
   using the arithmetic mean of purchased view probabilities above 0.5 for
   class one. The gate status, calibration errors, scores, verification
   indices and unresolved rows remain available for audit.

The observed wrong-vote score quantile controls a selection rule. It cannot
establish a 5% error bound for automatic labels on these incident panels.
That would require extra distributional evidence. The implementation makes
no such claim.

## SALIENT

The source is [Badine, Atechian and Al Chami, KAIS 2026](https://doi.org/10.1007/s10115-026-02729-x),
sections 4–5. The published academic-record task has three classes and a
pretrained ensemble. This binary adaptation charges for all in-pool
pretraining labels and keeps all six stages. The training set is necessarily
smaller than the original setting, so the widths, pool sizes and tree
implementation differ.

1. Standardize the public covariates. Fit a ReLU autoencoder with three
   encoder and two decoder hidden layers of width 64 for 50 epochs using
   Adam and batches up to 256. Cluster the 64-dimensional codes by K-means
   with five starts and up to 20 distinct centers.
2. Learn a linear map with an intercept from codes to public covariates by
   ridge least squares with penalty 0.00001. Match centroid outputs to the
   scale and range of those covariates.
3. In place of an external pretrained Tri-Training checkpoint, fit and
   freeze two 50-tree random forests and one 50-stage gradient booster using
   only the charged pilot. The forest depth cap is 10 and the minimum leaf
   count ranges from one to five with the pilot size. The booster uses depth
   three and learning rate 0.1. Concatenate the three binary posteriors into
   six coordinates. When only one pilot class occurs use its point mass.
   This replacement implements the frozen ensemble embedding stage. It does
   not recreate the original authors' prior training data or weights.
4. The trainable adaptation head has a 64-unit input projection, two residual
   blocks with batch normalization, ReLU and 30% dropout, a 32-unit hidden
   projection and two logits. The smaller width replaces the paper's
   1024/512 architecture for these small pools. Training uses full-batch
   cross-entropy gradients for 50 epochs and an initial step of 0.01, halved
   every 20 epochs.
5. Select up to ten low-confidence centroids with per-predicted-class quotas
   followed by uncertainty fill. Keep roughly half the remaining gold capacity
   available for subsequent active acquisition. A centroid has no recorded
   label, so purchase its nearest distinct eligible observed row in code space
   and assign that label to its centroid embedding for adaptation.
6. Iterate up to 15 active rounds with a boosted tree classifier, uncertainty
   sampling, distance from a nearest centroid and a deferred queue. The pool
   model uses scikit-learn's histogram gradient boosting with 50 iterations,
   depth cap seven and regularization one in place of XGBoost with Optuna.
   Class balancing uses SMOTE with up to five same-class neighbors, replicating
   a singleton. Candidate quotas scale the paper's 500 samples per group
   and 100 routed cases per round by pool size relative to 36,930, with
   capacity for the remaining budget over 15 rounds. Unavailable deferred
   slots draw from uncertainty rank. The pool classifier accepts predictions
   at confidence 0.95 or higher. Remaining high-uncertainty rows route to
   the adapter, also at threshold 0.95. Lower-confidence routed cases receive
   paid gold when affordable. Accepted labels join subsequent model fits.
   Stop at 15 rounds, exhaustion of eligible rows or exhaustion of affordable
   trusted calls. Return the final booster class for unresolved cases in the
   completion metric. A single observed class yields a point prediction
   for that class. When no bootstrap query fits, the completion rule uses the
   pilot majority.

The pilot, bootstrap and round records distinguish paid and automatic
assignments. SALIENT buys no weak outputs. Its public feature representation
has the same access terms as the other methods in this experiment.

## Verification

From the repository root run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s comparison/labeling -v
```

The tests check all three budget fractions, exact cell accounting, case
dispositions, deterministic selection after changing every unbought receipt,
small constant pools, thresholding with sufficient and insufficient errors,
and within-class SMOTE interpolation. These checks use generated unit-test
fixtures exclusively.
