# CHASe and uncertainty sampling on recorded incidents

**Reproduction.** The [comparison guide](../../README.md#reproduction) describes the public per-request results and how to regenerate full event ledgers. Commands below that read all paid observations assume complete ledgers. See [the inventory](../../LEDGERS.csv) for the archived subset.

This supplementary experiment adapts [Zhang et al., IEEE TKDE 37 (2025), 3088–3102](https://doi.org/10.1109/TKDE.2025.3547423).
The implementation follows [sections III-A to III-C of the author manuscript](https://arxiv.org/html/2504.17448v1).
It tests binary classification of whether the frozen reference made a mistake on each incident. It is an additional analysis of the same exposed 146 OpenRCA2 incidents. The twelve panels reuse incidents, and the existing predictors and their historical training costs are common to all arms.

## Experimental design

The program writes its source digest and protocol before reading the panel archive. It uses the exact same inputs, pilots and draw seeds as the [recorded study](../../recorded/README.md). Each of 12 panels has 16 paired draws and three acquisition caps. Each method receives a fresh access ledger. A randomly selected pilot of 15 incidents costs 600 units. Subsequent trusted labels cost 40 per incident. These methods access no optional proxy. Each arm uses 36, 58 or 87 total gold calls at caps of 25%, 40% or 60% of a full census. Spending is incremental to the historical predictor training budget of 4,600 units. Frozen confidence and metadata are the common public observations.

- **CHASe adaptation.** Simulate one client for each of Hotel Reservation, OpenTelemetry Demo and TrainTicket. Standardize public inputs on the fixed pool and append an intercept. Train a two-logit linear classifier from a Gaussian initialization with standard deviation 0.1. Each of five acquisition rounds has ten full-batch local epochs at step size 0.05. Count the local hard prediction changes between consecutive epochs, resetting the first change to zero at each round, as in Algorithm 1. Rank high counts first, breaking ties through seeded random numbers. The global model averages the local parameters in proportion to their paid training counts. An empty local training set contributes zero aggregation weight and keeps the incoming model.
- **Alignment and dormancy.** From round two use the cosine alignment loss in equations 8–11 with weight 0.3 and temperature 0.5. Among active cases, align cases above the client mean of previous change counts to the incoming global model, and the rest to the prior local model. Sample the alignment batch at the labeled batch size, with replacement only if necessary. Implement Algorithm 2 by freezing unselected zero-change rows and reopening a random half of dormant rows, rounded up, when fewer than three times the quota remain active. Reopen at least the shortfall to meet budget. Retain the last recorded change counts during dormancy. All active candidates fit in memory, so no further subset sampling is applied.
- **Local margin control.** Repeat this same training, alignment, dormancy and budget schedule. Change only the selection criterion to the smallest absolute gap between the two final local logits. This isolates the ranking decision within the chosen learning architecture. Later fitted models can differ because purchased labels differ.
- **Original uncertainty control.** Recompute the existing pilot-adjusted confidence ranking from the recorded study. Every one of the 576 runs must reproduce its original purchase sequence, observation digest, predictions, mistakes, seed and tariff.

The first two arms allocate the remaining gold capacity evenly across remaining rounds, rounding up. Within each round, allocate to clients by unbought population using largest remainders. A final training round incorporates the last paid batch. The global model predicts unpurchased cases. Purchased labels replace predictions exactly. This is a simulated three-client adaptation to a small tabular binary task. It changes the dataset, learner, client partition, training duration, participation schedule, quota policy and evaluation endpoint relative to the published study. It makes no claim about the original benchmark accuracy, privacy, communication efficiency or certification.

## Scoring and audit

Each record includes the complete query sequence, paid-label digest, final decisions, total spending and residual mistake count. The two learning arms also log the quotas, selected variation counts and number of dormant rows at each round. The reported outcome is the percentage of all 146 decisions still incorrect after acquisition. For each draw average over all twelve panels, then form CHASe minus each comparator at each cap. Resample the 16 paired draw indices 20,000 times with seed 410125, retaining the dependence among all six contrasts. The 95th percentile of the maximum absolute centered and bootstrap-standardized deviation yields approximate simultaneous intervals. These quantify Monte Carlo variation at fixed data, within this six-contrast family only. They do not describe across-corpus uncertainty.

From this directory, with the recorded study dependencies installed, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B run.py fresh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest -v test_chase
```

Use a new output directory each time. The unit tests check the saved records in `records/`, the gradient against finite differences, the paper's five-checkpoint example and behavior after altering all unpurchased responses. Each generated `hashes.json` covers the compressed records, the design and the summary. Numerical replay uses the scientific versions recorded in `../../recorded/protocol.json`.
