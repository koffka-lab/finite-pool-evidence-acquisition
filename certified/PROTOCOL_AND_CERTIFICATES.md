# Prospective certified expenditure-to-radius study

## Question and executed target

The study asks how much paid evidence a declared executable policy acquires to return a certificate with a requested Frobenius radius. It does not score a predictor. Each world has eight clients, 1,024 original TRAIN cases per client (8,192 total), 32 fixed features and 12 fine labels grouped into four coarse classes. The public feature generator, price multipliers and two-profile, six-permutation channel dictionary are copied without modification from the preceding simulator. Its generated TEST arrays are neither supplied to policies nor scored.

The target is

\[
M_C=\sum_{i=1}^8\frac{1/8}{1024}\sum_j C e_{y_{ij}}x_{ij}^{\mathsf T}.
\]

The radii are 0.05, 0.10 and 0.20, the existing manuscript diagnostic grid. No new confirmation outcome selects a radius. There are two scheduled tool epochs with the same target; the profile and within-family permutation change at the second epoch. The cumulative caps are 25% and 50% of that world's trusted-label census tariff. Caps are cumulative across epochs; a method can retain unspent budget. Different radius/task comparisons are separate runs from an empty bank.

The whole-run failure allowance is 0.05. Channel methods reserve 0.01 for time-uniform confidence over all eight clients and both declared epochs, and 0.02 for each of at most two fresh moment estimates. A pure gold policy needs no channel confidence and uses 0.025 per estimate. The structurally blind fixed-family/fine policy is prospectively the pure gold endpoint and receives the same allowance. Gold fallbacks selected after other paid acquisition retain the method's declared allowance. Repeated training is absent; retaining a certified estimate consumes no new failure probability.

## Terminal decision and calibration approximation

The executable channel controller uses a declared finite library of affine-repaired nominal decoders. A terminal weak decoder must have zero task defect over the entire relevant confidence set. It therefore cannot spend production merely because the planning posterior favors one channel. Gold is always an available terminal source. The shared and fixed-source heuristics give each client one eighth of the total variance allowance, without changing its original target weight. The pure gold reference instead uses continuous minimum-cost global allocation against the total variance allowance with heterogeneous client prices and finite-population caps, then charges and checks upward rounding. It is not claimed to solve the integer allocation exactly. For each source/decoder pair the controller calculates the smallest integer sample count attaining that variance allowance; it selects the least expensive admissible pair. This is exact cost minimization within the equal-variance, single-source terminal library, not the original continuous design or a globally optimal adaptive policy.

Before production, a bounded audit rule compares the current terminal tariff with a perfect-channel terminal planning score for the current remaining pool. It buys a predictable new anchor or fresh call on a paid anchor only while the possible reduction exceeds that action's tariff and the perfect-channel current-pool design still fits the local audit planning cap. This score is not a lower bound after arbitrary future gold acquisition changes the remaining pool. Among those actions it uses task-equivalence information per incremental tariff. At most 64 audits/client/epoch and 20% of the locally available stage cap can fund calibration. The production plan is then fixed across every client before any production outcome is observed. If its complete planned tariff exceeds the remaining global cap, the method reports failure to certify and pays only its already incurred audits; no unsuccessful run is reported as a cost saving.

The comparisons are certified gold; fixed family, cheap, medium and deep production with the same paid shared-channel calibration opportunities and gold fallback; the shared controller; a source-specific confidence/no-transfer controller; a no-weak-retention controller; and the funded covariance rectifier below. The no-transfer controller does not audit a source whose optimistic own production plan cannot improve the current terminal choice. Every method retains purchased gold. The retention-disabled arm discards only old weak moments/certificates, so an already adequate gold-only certificate is retained freely. It does not compel an otherwise unnecessary purchase.

## Valid conditional channel certificate

Condition on the paid history and a frozen plan, with the actual channel retained in its confidence set. Let a client's remaining population have size M, fraction alpha, and mean squared feature norm Bbar². For one corrected stream, let m² bound the largest squared conditional corrected mean and w² bound its largest within-case output variance over the confidence set and fine labels. Its contribution to trace variance is bounded by

\[
(p_i\alpha_i)^2\overline B_i^2
\left\{\frac{M_i-n}{n(M_i-1)}m^2+\frac{w^2}{n}\right\}.
\]

The first term is zero for a singleton or census; the second persists for a noisy census. Independent index streams are sampled uniformly without replacement, and each stochastic query is fresh. Known gold enters exactly with its original p_i/N_i normalization. The radius is the summed numerical task-defect bound plus sqrt(V/delta_M). All conditional counts and matrix choices may depend on paid history, because production is independent and frozen afterwards. The time-uniform channel event and the two conditional production events give the stated whole-run union bound. The evaluator's actual errors and latent channels never enter a decision.

## Funded multiple-proxy covariance comparator

The comparator purchases 16 uniform remaining-pool gold labels/client/epoch and one fresh call from every source on each pilot row. Gold is charged once and every weak call is charged. It estimates the 5-by-5 trace covariance of the gold moment and four nominally decoded proxy moments using only these observations. Decoders use the paid pilot's planning posterior. The covariance has fixed 10% diagonal shrinkage plus a numerical ridge. All paid pilot labels remain in the exact target contribution.

For each of the 15 nonempty proxy subsets S, the comparator considers a paired gold-plus-proxy residual stream and independent singleton proxy streams. Its remaining-pool estimator is

\[
\overline{Y-\sum_{a\in S}\lambda_a P_a}^{\,(0)}
+\sum_{a\in S}\lambda_a\overline{P_a}^{\,(a)}.
\]

The stream index samples are independent; all calls are fresh and paid. Each component estimates the same remaining population, so their proxy expectations cancel for any decoder and any stationary true channel. Signed powers are clipped to the prospective range [-2,2]. Five alternations update powers using the empirical covariance at current counts, then allocate counts against the valid bound described next. Every eligible iterate and the paid-pilot gold fallback compete by complete terminal tariff. This is a bounded multiple-proxy allocation method, not a claim to reproduce the full MultiPPI estimator or inherit its minimax or asymptotic guarantees.

For fixed powers, write mu_a(h,k)=D_a Q_a^h e_k and w_a(h,k)=E_h||D_a e_U||²-||mu_a(h,k)||². The paired stream has conditional mean

\[
Ce_k-\sum_a\lambda_a\mu_a(h,k)
\]

and within-case trace variance sum_a lambda_a² w_a(h,k), since fresh source outcomes are independent conditional on the fixed world and case. A proxy-only stream has mean lambda_a mu_a and variance lambda_a² w_a. Taking maxima over the paid confidence set and labels, then applying the same finite-population/fresh-noise decomposition, bounds each independent stream. The total estimator is conditionally unbiased. Thus its certificate is based on the same supplied channel assumptions and failure funding as the proposed controller, not on an empirical covariance confidence claim.

Each stream's bound is a_g/n_g-b_g. For fixed coefficients, continuous minimum-cost allocation has n_g proportional to sqrt(a_g/c_g), subject to 1<=n_g<=M; a one-dimensional search enforces the variance target. Upward rounding is charged and rechecked. Source counts, powers and subset are fixed before production. The covariance estimate chooses powers and candidate paths, while the robust bound determines whether the complete plan can actually be certified.

The nearest source is Cowen-Breen et al., *Multiple-Prediction-Powered Inference*, ICLR 2026, Sections 4.1–4.2: the paper jointly chooses subset observations and linear coefficients using source covariance, and discusses funded covariance learning/reuse. This implementation differs in its fixed finite target, matrix trace objective, restricted subset pattern, bounded alternating search, exact known-label contribution, and dictionary-based finite-sample certificate. It reports those restrictions as part of the comparator, rather than naming it unqualified MultiPPI.

Primary paper: https://proceedings.iclr.cc/paper_files/paper/2026/file/d79ead018586772763ee1e486bd12b3a-Paper-Conference.pdf

## Freeze, evaluation and records

Only old development seeds 7101–7104 are used before the prospective freeze. The confirmation namespace is 920260901–920260932, declared before generation. Every world, task, radius, method and both epochs remain in the results. The code and complete vendored source closure are hashed in protocol_frozen.json before the first confirmation world is generated. Confirmation refuses a source-hash mismatch. Output directories are explicit, and existing records are not overwritten.

Records contain the paid audit decisions, complete selected plan and supports, channel/moment bounds, production commitments, full query tariff ledger, realized moment, actual post-decision error, target hashes, CPU/elapsed time and serialized provider-message bytes. The latter are logical payloads of the simulated interface, not a physical-network benchmark. The world generator/cache setup is reported separately from policy computation. Production is attempted at most once per epoch; a failed planner does not repeatedly inspect production outcomes.

Report success/failure counts first. Report actual cost for all runs and cost among jointly successful paired runs; a lower cost from a failed certificate is not a saving. Coverage is recorded as the number of worlds with any returned certificate violation, divided by all worlds, as well as descriptive returned-estimate containment. Pointwise bootstrap intervals resample whole paired worlds. Different tasks/radii/methods are dependent comparisons, and no family-wise bootstrap guarantee is claimed.

## Portable commands

From this directory, run development with `python run_certified_study.py --root . --output development --mode development --workers 2`. Freeze once with `python run_certified_study.py --root . --output . --mode freeze`. Then run `python run_certified_study.py --root . --output confirmation --mode confirmation --workers 2`. Reconstruct summaries without new acquisitions with `python run_certified_study.py --root . --input confirmation --output replay --mode analyze`. The input may consist of config.json, all_rows.json and world_compute_records.json only; no raw worlds or new labels are required. Python, NumPy, SciPy and threadpoolctl versions are recorded. Every worker uses one BLAS thread.

## Exact finite analogue and its limitation

The seven existing finite configurations are evaluated with the same restricted zero-defect single-source/SRS library and second-moment/Markov radius rule, together with its perfect-channel current-pool audit planning test. It chooses essential trusted censuses in all seven; all conservative cost gaps are reported. These are limitations of that particular library and certificate construction. They do not imply that moment certification in general is stricter than worldwise risk: an exactly risk-evaluated worldwise-valid estimate already has a valid radius, and the LP policies can be certified that way. Biased interval-center estimators and randomized risk-budgeted actions excluded by this library can be useful, especially for approximate targets.
