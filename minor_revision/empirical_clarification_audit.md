# Empirical clarification audit

Status: **passed**. This change clarifies the manuscript against the frozen implementation. It changes no acquisition, selection, fitted model, statistical computation or numerical result.

## Assigned manuscript changes

- `manuscript/revision_certified_method.tex` now defines the current admissible tariff and the optimistic minimum over singleton-hypothesis checks, then states the exact audit stopping inequalities under `eq:minor-calibration-stopping`. It specifies the local remaining planning cap, the entry-time 20% audit allowance (Gamma_i, distinct from the purchased-label set), the 64-audit count limit, complete proposal costs, no-information termination, numerical tolerances and the aggregate frozen-production check. It also makes clear why the optimistic score is not a global lower bound after future gold purchases.
- `manuscript/supplement_sections/novelty_calibration_details.tex` adds `sec:minor-calibration-bootstrap`. It defines the six-cell family, paired whole-world resampling, conditional joint-success estimator, bootstrap standard deviations, maximum critical value, sparse-cell rule and the separate all-world actual-cost family. The existing numerical results are not retyped or changed.

## Source correspondence

The stopping description was checked against `best_local_plan`, `choose_audit`, `plan_channel_policy` and `execute_policy` in the frozen certified core. The uncertainty description was checked against `analyze_confirmation`, `max_standardized_intervals` and the recorded configuration in the frozen calibration-stopping study.

The singleton planning score is not an expectation over the next audit or globally optimal information acquisition. The five estimable conditional intervals do not cover the omitted sixth contrast; the two six-cell cost families do not jointly constitute one 95% simultaneous family. Zero bootstrap variation prevents a simultaneous interval, while saved pointwise quantiles can still coincide.

## Bounded verification

All 178 checked code/data/result files retained their before-edit SHA-256 values. All 10 experimental source files match the prospective freeze. The two requested labels occur once, and LaTeX begin/end environments balance in both edited files. No experiment, acquisition, fitting procedure, bootstrap or other outcome analysis was rerun. The root agent handles document compilation and integration.

Only the two assigned manuscript files and this JSON/Markdown audit pair were written by this task. The JSON receipt contains the before/after manuscript hashes, exact source-to-text mapping and the immutable-file hash inventory.

