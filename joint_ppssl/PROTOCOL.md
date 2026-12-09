# Joint PP-SSL selection and new synthetic confirmation

This experiment addresses selection parity in the paired prediction extension. It does not replace the original 80-world study, establish a new certified controller, or enlarge the candidate family after observing new outcomes. All previous manuscript sources and results remain untouched.

## Scientific source and common design

Scientific acquisition, feature generation, paid-label accounting, gradients, online powers and safe Gram steps use byte-preserved copies of the recovered historical simulator. The wrapper changes only joint reference selection, independent seeds, record organization and a separately declared pilot-mixture ablation. Eight clients, 1,024 training cases and 512 held-out cases per client, 32 public features, twelve fine classes, original client weights, source tariffs and unknown-family dictionary remain unchanged. Feature SDs 0.30/0.50, coarse/fine ontologies, and reference caps 0.05/0.10 give eight conditions. Candidate caps remain 0.049/0.099. Development worlds remain 7101--7108. Existing candidate and gold policies, mixtures and checkpoints are inherited unchanged from the original frozen confirmation configuration.

## Joint reference menu

The menu contains exactly the 18 already-declared acquisition tuples: source indices 0,1,2,3 crossed with pilot sizes 8,16 and unlabelled-to-labelled ratios 1,4; plus source0/pilot4/ratio2 and source1/pilot4/ratio2. Each tuple receives mixture multipliers 0,0.5,1,1.5,2 and checkpoints 1,2,5,10,20,40,75,150,300,600,1200 jointly. It is the complete specified historical menu, not every possible PP-SSL configuration.

The eight development worlds yield 1,152 independently acquired banks, 5,760 trajectories and 63,360 checkpoint scores. Selection occurs only after the whole grid finishes. Within each condition, minimize mean development cross-entropy jointly over the entire recipe. Mean complete computation, number of updates and stable recipe identifier break exact ties. No confirmation outcome participates in selection.

## Independent confirmation and mechanism comparison

The new confirmation comprises exactly 80 worlds, seeds 8801--8880, fixed before development begins. Both feature regimes share the same underlying world stream and are paired conditions. Each condition compares the unchanged candidate, unchanged efficient gold recipe and jointly selected PP-SSL recipe, totaling 1,920 acquisitions and primary policy executions. Every candidate bank also supplies one zero-mixture continuation at the identical original candidate checkpoint, giving 640 additional trajectories without additional labels. This tests the incremental uniform-pilot mixture; the zero endpoint still retains purchased pilot contributions already present in the base bank. It does not disable calibration or all pilot reuse.

After full development, freeze selections, source and configuration hashes and analysis specification. Root review is recorded before new confirmation starts. No new confirmation seed is generated before that review. All outcomes, including unfavorable means and intervals crossing zero, remain reported; there is no performance-dependent stopping, sample enlargement or policy change.

## Outcomes, resources and uncertainty

Primary endpoint: clean client-weighted held-out cross-entropy. Primary assigned cost is J = acquisition tariff + 10 times complete process seconds + 10^-6 times logical payload bytes. Report raw tariff, paid gold labels, tool calls, acquisition CPU/elapsed/payload, continuation CPU/elapsed/payload and complete resources separately. Method clocks include the historical acquisition and planning scope and each method's own setup/training; world generation, evaluation, serialization and research orchestration are separate. A reused bank's acquisition is counted once physically and included in each hypothetical standalone policy cost. Two workers and one BLAS thread per worker are the maximum. Shared-host elapsed time is descriptive.

The primary simultaneous family has 32 coordinates: 16 candidate-minus-reference CE differences and the corresponding 16 J differences. Use 20,000 common whole-world bootstrap resamples, seed 202612088801, and the 95th percentile (higher convention) of the maximum absolute centered bootstrap mean divided by the original between-world standard error. Constant coordinates are reported separately without an inferential superiority claim. All 80 paired worlds enter every coordinate; paired conditions are not independent replications. These are approximate intervals, not finite-sample coverage guarantees.

The eight candidate-minus-zero-mixture CE contrasts form a separate simultaneous family, using the same fixed resampling scheme. Secondary accuracy, macro recall, macro-F1, Brier score, ten-bin calibration error, per-condition effects and all 15 original resource-price combinations remain descriptive. The fixed primary comparison is not replaced by a favorable sensitivity.

## Verification and preservation

Before the long development grid, independent numerical checks verify the mixture formula, derivative, endpoint Gram bound, zero-mixture identity, paid-cap compliance and bank invariance in two development cells. Final saved-output checks verify complete counts, source/configuration locks, identical candidate and zero-mixture banks, paired original world/client weights and reconstructed model scores. Compact reproducibility records preserve recipes, seeds, acquired receipts, irreproducible clocks, model coefficients and score arrays; raw deterministic banks can be regenerated from the frozen source. Historical results are never overwritten.
