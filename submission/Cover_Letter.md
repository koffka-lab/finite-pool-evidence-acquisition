9 December 2026

Editor-in-Chief
Knowledge and Information Systems

Dear Editor,

Please consider my manuscript, "Certified Evidence Acquisition with Cost-Aware Semantic Calibration", for publication as a research article in Knowledge and Information Systems (KAIS). The paper connects the cost of learning what an imperfect source means for a task with the cost of acquiring enough evidence to certify the requested learning statistic. It treats source interpretation, task semantics and evidence purchase as linked decisions in a finite data pool.

The principal theoretical contribution is an exact cost-error frontier over all common adaptive policies for a structured finite-channel class with at most one query per noisy source and a priced perfect-label option. A mixture of three admissible protocols attains this frontier. The construction establishes an unbounded gap between the specified pairwise information-count relaxation and attainable acquisition cost while confidence and source noise remain fixed. It identifies both the additional expenditure required by a decision rule valid in every admissible world and a policy that achieves the correct frontier. Censored information bounds and finite-history optimization make the treatment compatible with perfectly informative queries that have a finite purchase price.

The complementary methodological contribution is an executable controller that charges semantic calibration and evidence production to one budget. An ontology determines which source distinctions matter for the requested coarse or fine task; calibration is directed toward those distinctions. Under the supplied channel dictionary and sampling model, the controller certifies returned estimates of a fixed label-dependent learning statistic and reuses an adequate certificate while its target remains unchanged. Building on noisy-label correction and prediction-powered inference, the contribution is the integration of paid task-dependent calibration, production planning and certified reuse into the acquisition decision itself.

The empirical contribution is a matched experiment that identifies the value of the calibration-stopping rule. Across 64 independently generated evaluation worlds, the two arms share the semantic model, audit ranking, source menu, production library and certificate; the comparator uses development-selected fixed calibration budgets. At the prespecified radius of 0.10, both policies certify every world on both tasks. Adaptive stopping reduces total acquisition tariff by 0.92% for coarse tasks and 1.45% for fine tasks, and audit counts by 60.8% and 50.0%, respectively. Production choices and tariffs are identical, attributing the savings to calibration. A separate 80-world prediction study reports 2.56–10.62% lower mean cross-entropy than the jointly selected prediction-powered reference across all eight evaluated conditions.

The relevance to KAIS is direct. The exact frontier contributes to the computational foundations of deciding when information is sufficient for a valid task decision. Ontology-dependent calibration addresses knowledge engineering by determining which distinctions heterogeneous sources must preserve for the requested task. Certification and stopping address uncertainty management and decision support by connecting a specified error requirement to a paid evidence-acquisition decision. Reusable learning statistics connect these decisions to learning and adaptation in client-weighted data settings. Together, these contributions offer KAIS readers a concrete framework for reasoning about the meaning, sufficiency, cost and reuse of information in learning systems.

The versioned public research release provides the manuscript, complete technical supplement, executable code, saved experimental records and reproduction instructions. I am the sole and corresponding author. No external funding was received, and I declare no competing interests.

Research materials: https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-09

Sincerely,
Koffka Khan
Department of Computing and Information Technology, Faculty of Science and Technology
The University of the West Indies, St. Augustine, Trinidad and Tobago
koffka.khan@sta.uwi.edu
