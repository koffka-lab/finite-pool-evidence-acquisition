# A first-affordable certificate as a stopping control

**Reproduction.** The [comparison guide](../README.md#reproduction) describes the public per-request results and how to regenerate full event ledgers. Commands below that read all paid observations assume complete ledgers. See [the inventory](../LEDGERS.csv) for the archived subset.

This experiment isolates stopping in the original calibrated controller. It uses 64 fresh synthetic incident worlds and the same two task resolutions, three radii and price schedule as the prior matched study. Three rules applied separately to each request give 1,152 executions. The estimand is the norm error of a fixed population label-feature moment. OpenRCA2 and prediction experiments have different data and estimands.

## Intervention

* **Adaptive** calls the unmodified shared controller. The original rule asks whether the optimistic improvement in planned expenditure warrants another audit.
* **Fixed** uses the original development-selected count limit per client. Both tasks use 48 at radius 0.05 and 64 at 0.10 and 0.20. We take these values from the [prior lock](../../novelty/calibration_stopping/protocol_frozen.json) without reselection. A lack of affordable informative audits may stop acquisition earlier.
* **First** evaluates the complete candidate production plan before purchasing any audit, then after every paid audit. It stops at the first plan on this path whose certified radius fits the request and whose combined expenditure fits 25% of the trusted census tariff. The candidate for each client minimizes expenditure over the common single-source library including the gold fallback, under that client's equal share of the variance allowance. The rule visits clients in the stored order. It moves on once a client's current planned cost plus that client's audit spending fits the nominal 25% share of its own census, at the common calibration limit, or if no eligible action remains. It does not revisit earlier clients. The actual return test always uses the global tariff and error bound. A feasible global plan can be accepted when some local costs exceed nominal shares. The rule only recomputes the affected client's plan because only that client's bank and confidence set change.

The first-affordable strategy is a simple new control, with no claim of optimality. A failed search on its path does not establish infeasibility across arbitrary paths. All three rules use the original task-information-per-tariff ranking, the same four-source menu, a maximum of 64 calibration audits per client, a 20% share of the client's first-epoch budget for these audits, and the original executor. One worker's fresh evidence store is specific to one request. The random ordering of requests within each world is independent of outcomes. Every method starts from an empty bank. Paired paths share potential outcomes for identical queries but can encounter different histories. Labels and true source parameters are confined to the original paid provider and post-acquisition evaluation. All required production purchases are fixed before their outcomes are observed.

The two-epoch confidence schedule remains intact. Only epoch zero is executed. The channel error budget is 0.01 across two epochs and eight clients, and the moment error budget is 0.02 for each epoch. The full 0.05 guarantee is per policy, task and radius under the stipulated channel and sampling assumptions. It is not a simultaneous bound on all reported comparisons or a guarantee of returning. At the looser radius, checking affordability at time zero can make immediate gold-only estimation a viable option.

## Design and evidence

The local [lock](protocol.json) records the new policy and source hashes, evaluation seeds 731220001 through 731220064, fixed counts, primary radius 0.10, paired analysis plan and software versions. Its SHA-256 is `42f551b94323943b4022f9d229d4858254f56c3834930c5af9e17b5cc42f469f`. The acquisition implementation and plan were locked locally before generation. This was not an external preregistration. The analysis and verification scripts implement this plan. No selection uses the new outcomes. The source hashes for the shared components agree with those of the prior experiment.

* [Cell summaries](results/cells.csv) include exact pointwise 95% Clopper–Pearson return intervals, error counts, average tariff as a percentage of the trusted census, audit and production costs, costs incurred on failures when present, process CPU and logical payload. Costs include all failed attempts.
* [Paired contrasts](results/contrasts.csv) list both returns, one-sided discordances and neither return, with unadjusted two-sided exact sign tests conditional on the number of discordances. These tests are exploratory across cells. The conditional cost difference uses only joint returns. The all-world difference includes every request. Positive differences mean the adaptive arm cost less. Both differences are measured in percentage points of the census tariff. Relative reductions are percentages of the comparator's mean on joint returns. The cheaper, tied and costlier counts compare adaptive expenditure on those same paired returns with tolerance 1e-10 percentage points. Ties on a subset do not establish equivalence.
* The 20,000 bootstrap replicates resample whole paired worlds with replacement using the same world indices for all cells. Each contrast is centered at its sample estimate and divided by the sample standard deviation of its resampled estimates. The 0.95 quantile of the maximum absolute standardized deviation gives the multiplier for approximate simultaneous 95% intervals. The conditional and all-world sets are separate families with up to 12 contrasts each. A conditional interval is omitted for fewer than two joint returns or a zero denominator in any replicate. A bootstrap standard deviation of at most 1e-14 also suppresses an interval. A missing point estimate means no joint return. A low cost when a procedure abstains is not evidence of efficiency.
* [Requests](results/requests.csv), [world timings](results/world_times.csv) and [analysis audit](results/audit.json) distinguish policy clocks from world setup and storage, and include the deterministic scientific digest with clocks removed. CPU and wall time are descriptive and measured under concurrent workloads. The summed world times exclude each worker's last archive flush. The driver clock includes acquisition execution and world-file creation. The separate checks and repacking are outside this timer.
* [Archive](records/manifest.json) covers all paid ledgers, including trusted and weak observations with their case IDs, client, source, phase, repeat history, tariff and serialized payload. It also contains the selected plans and decoders, confidence sets, returned moments, realized errors, first-affordable checks, timing summaries, feature and target hashes and evaluator metadata. Per-event CPU and wall clocks are omitted. Each xz stream holds eight worlds in ascending seed order. A world contains one metadata line, 18 request lines in execution order and one timing line. `archive.unpack` validates the file and world checksums and yields these three components.
* [Verification](verification.json) regenerates the world features and evaluator labels. It reconciles trusted acquisitions, weak call identities and repeat indices, tariffs, per-client caps and production records. It recomputes confidence supports from paid audits and all returned moments using the saved observations and decoders. This is a consistency check of the saved results, not another sample of worlds.

## Reproduction

Use the pinned Python, NumPy, SciPy and threadpoolctl versions in the lock for matched numerical reproduction. From `comparison/certified_run`, choose new, absent destination paths.

```sh
export PYTHONDONTWRITEBYTECODE=1
python -m unittest -v test_stopping.py
python analyse.py records replay_results
diff -r results replay_results
python verify.py records replay_verification.json
cmp verification.json replay_verification.json
python table.py replay_results > replay_table.tex
python -c "from pathlib import Path; assert Path('replay_table.tex').read_text() in Path('study.tex').read_text()"
```

For a new execution using the exact locked seeds and retained upstream code, run the following commands. Hashes of scientific results can be compared independently of runtime measurements.

```sh
python experiment.py run --output fresh_work --workers 4
python archive.py fresh_work fresh_records
python analyse.py fresh_records fresh_results
python verify.py fresh_records fresh_verification.json
python -c "import json; x=[json.load(open(d+'/audit.json'))['science_sha256'] for d in ('results','fresh_results')]; assert x[0]==x[1]; print(x[0])"
```

The original execution used concurrent repacking and verification. `archive.py --follow` waits for each closed world file, `analyse.py --follow` consumes the closed archives and checks the final manifest, and `verify.py --follow-raw DIRECTORY` checks the very same uncompressed bytes against the completed manifest. The sequential commands above read the preserved archive directly. Run times and hardware can differ across hosts. The existing lock and results are never replaced by these commands.
