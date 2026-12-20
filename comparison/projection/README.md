# A common scalar target on the 64 synthetic worlds

**Reproduction.** The [comparison guide](../README.md#reproduction) describes the public per-request results and how to regenerate full event ledgers. Commands below that read all paid observations assume complete ledgers. See [the inventory](../LEDGERS.csv) for the archived subset.

This evaluation compares the first coordinate of the certified estimate against methods that directly estimate a scalar from paid evidence. It shares the populations, channel draws, ontology and price schedules of the [first-affordable comparison](../certified_run/). Each world has eight equally weighted clients with 1,024 cases each. The target is

$$
M_{0,0}=\frac18\sum_{i=1}^{8}\frac1{1024}\sum_{j=1}^{1024}x_{ij,0}\mathbf 1\{y_{ij}\in\{0,1,2\}\}.
$$

Features include an initial column of ones **before** normalization. Its normalized value varies with each feature vector. The target therefore differs from a raw class frequency. The experiment uses this single coordinate because both the paid scalar methods and the matrix controller can estimate it under exactly the same public map. It does not establish accuracy across all coordinates.

## Design and interpretation

The [primary protocol](protocol.json) fixes seeds, caps, estimators, uncertainty family and source hashes. This additional design was locked locally while the separate matrix run was in progress. Its analysis uses the preselected coarse radius 0.10 and the adaptive arm of that run. The matrix controller sees a finite channel dictionary, may use refreshes and a global 25% budget, and attempts to return a certificate for all 128 entries. Its scalar measurement uses the value already returned, with the controller billed for the entire matrix. The external methods target the scalar directly. Their fixed caps are applied per client. The 25% condition gives the same total spending limit, while the 10% sensitivity is near the earlier matched study's mean tariff. No method uses the realized price or outcomes of another method to select queries. Unequal spending, different outputs and the controller's structural information limit the interpretation of rankings.

All policies use the original paid provider. Gold costs 40, the four weak sources cost 1, 4, 12 and 24, with each price multiplied by its client's original multiplier. Each gold or fine-source reply supplies the normalized first feature times an indicator that its category belongs to the first coarse family. A family-channel response uses the indicator of category zero directly. The caller receives the resulting scalar values only after purchase. Only first draws are requested by the external methods. The source choices and prices are unchanged across all 64 paired worlds.

MultiPPI uses all 31 nonempty measurement patterns and AM-PPI all 15 nonempty proxy subsets. PPAT uses the cheapest deployment proxy and samples trusted labels sequentially. Each method buys the same 32 random pilot cases per client at all five sources. The gold-only control buys a simple random sample of trusted labels with the common permutation, with no proxy purchases. See the [estimator notes](../estimation/README.md) for equations and implementation decisions. The solver-status counts in the [audit](analysis/audit.json) record every MultiPPI call, including approximate allocations. Code checks tariff feasibility and the coefficient constraint separately from convergence.

A [separate PPAT sensitivity](pilot_protocol.json) removes the charge for three weak pilot sources that PPAT does not use. It buys gold and the cheapest proxy on the same pilot, yielding exactly 32 more trusted labels per client at the same total cost. The sensitivity code caches a deterministic kernel only after both caps have separately purchased all their inputs. It records combined timing for this pair. Independent checks establish that every common pilot and deployment-prefix observation matches across both PPAT treatments. This sensitivity was designed during acquisition, before inspecting projected scores. It is descriptive and excluded from the eight-contrast primary family.

## Outputs

- [Primary summary](analysis/summary.csv) and [paired world rows](analysis/worlds.csv). `cap` is a fraction of census. `tariff_percent` is the mean of the 64 actual percentages. MAE and RMSE use returned estimates. Positive MAE differences indicate lower absolute error for the projected controller. The intervals use 20,000 paired whole-world bootstrap samples, a fixed standard deviation per contrast and a common maximum absolute standardized quantile across the eight nonconstant contrasts. If the matrix policy abstains, its own and paired errors are restricted to return cases. The individual external errors remain unconditional. CPU and elapsed seconds are descriptive per world including all clients and exclude evaluator setup.
- [Minimal-pilot sensitivity summary](sensitivity/pilot_summary.csv) and [paired results](sensitivity/pilot_worlds.csv). The signed difference is minimal-pilot PPAT minus common-pilot PPAT.
- [Primary records](records/) and [sensitivity records](pilot_records/) retain all paid observations, ordered IDs, raw discrete replies, estimates, resource accounting, solver diagnostics and archive digests. Each compressed line is one world. Primary receipts use the order client index, source index, case indices, replies. Source zero is gold. Sensitivity receipts pair case indices with replies within each client. Reproduction also needs the existing [matrix records](../certified_run/records/).
- [Tests](test_projection.py) and [recorded test results](TEST_RESULTS.txt) cover projection, source mapping, purchase rejection, deterministic kernel reuse and interval handling.

## Reproduce

From `comparison/projection/`, with the pinned environment and fresh destinations, run the following.

```sh
python -B test_projection.py -v
python -B analyze.py --output replay/main
python -B sensitivity.py --output replay/sensitivity
```

The first analysis verifies the two archived studies, joins the population and target hashes, checks paid receipts and recomputes the summaries. The second analysis verifies paid prefixes and the minimal-pilot bills. No new observations are generated by analysis.

To repeat acquisition independently in a fresh directory, run

```sh
python -B run.py run --output replay/regenerated
python -B ppat_pilot.py run --output replay/regenerated_pilot
python -B analyze.py --records replay/regenerated --output replay/new_main
python -B sensitivity.py --records replay/regenerated --pilot replay/regenerated_pilot --output replay/new_sensitivity
```

The source locks are already included. The default matrix input is the archived [full-matrix run](../certified_run/records/). Pass `--matrix PATH` to `analyze.py` to use a regenerated copy of that run. Timings and corresponding archive digests can vary on rerun. Repeating a seed produces the same population and does not add an independent statistical replicate.

To reconstruct the numeric table embedded in [study.tex](study.tex), run `python -B render.py` from this directory.

## Allocation solver diagnostic

Initial MultiPPI solves sometimes returned nonzero optimizer exit codes. All these runs remain in the primary output. The [solver sensitivity](solver_protocol.json) repeats every client and both caps using the [independent dual implementation](../estimation/validated_multi.py) to check the continuous allocation. Rounding, coefficient reconstruction, pilot observations and price schedule are held fixed. The relative primal–dual gaps concern continuous design efficiency only. The estimated covariance matrix and final integer decisions still introduce approximation.

The [client log](solver_analysis/solver_clients.csv), [world estimates](solver_analysis/solver_worlds.csv), [summary](solver_analysis/solver_summary.csv) and [ordered purchases](solver_records/) support this descriptive analysis. Recompute the summaries or regenerate allocations with fresh destinations.

```sh
python -B solver_check.py --output replay/solver_check
python -B solver_run.py run --output replay/solver
python -B solver_check.py --solver replay/solver --output replay/new_solver_check
```

## Independent receipt audit

Run `python -B audit.py --output response_check.json` to regenerate the [provider and replay check](response_audit.json). First, it compares every purchased discrete response against the original seeded provider. It batches repeated identities across arms because these estimators only request draw zero. It also recomputes prices and the target via the first-family indicator. Second, on four evenly spaced worlds, it supplies each method with its own purchased entries and public covariates alone. Any unpurchased or repeated request fails this replay. All 384 client estimates across these 48 runs exactly matched their saved values in the recorded computation.
