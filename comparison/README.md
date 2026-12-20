# Certified Evidence Acquisition with Cost-Aware Semantic Calibration

**[Manuscript](paper/manuscript.pdf) · [Technical supplement](paper/supplement.pdf) · [Source and method notes](literature/SOURCES.md) · [Reproduction guide](#reproduction)**

The current article is in this directory. The original [9 December research release](https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-09) supplies the earlier studies. The prior submission and its reproduction instructions are preserved at the repository root.

## Current evidence and editable sources

[All winners and uncertainty intervals](extension/RESULTS.md) · [CPU replay and new acquisition](extension/README.md) · [Editable ZIP](paper/KAIS_sources.zip)

With the centered bound at radius 0.10 and the 25% cap, adaptive stopping used 0.989% and 3.755% of the coarse and fine census bills. Fixed stopping used 1.081% and 3.946%. Both served every request. The external EffECXtive ranking tied on coarse tasks. Its fine-task difference was unresolved. The first affordable rule served more fine requests at the stricter radius 0.05 and 10% cap. On held-out digits, paying for historical labels reversed the cost advantage over trusted verification.

In a [two-stage CPU check](extension/retune/README.md), development selected limits of 56 and 64. Adaptive stopping cost 10.41% and 4.70% less on 64 fresh paired test worlds. In a [post hoc check](extension/incidents/simple/README.md), adding difference and regression estimators changed the numerical minima at all three caps. None of the nine paired intervals among these two and finite-population Cross-PPI excluded zero.

The new studies enforce both scalar caps, compare the stronger trusted rule across the original panels and use 64 new paired incident orders across eleven rate estimators and nine classification policies. They expose the limits of the earlier results. In particular, the original scalar reference exceeded the 10% allowance in 27 worlds. Use the [hard-cap comparison](extension/scalar/README.md) and [centered contrasts](extension/coordinate.csv) for that question.

## Earlier results with the original production bound

At the primary error radius of 0.10, all three rules returned certificates in all 64 new paired worlds for both tasks. Costs below include all purchases as percentages of the price of verifying every label. The final two columns are reductions relative to each comparator's own mean bill, calculated before rounding.

| Resolution | Adaptive | Selected fixed budget | First affordable | Saving vs fixed | Saving vs first |
|---|---:|---:|---:|---:|---:|
| Coarse | 9.45% | 9.54% | 22.81% | 0.97% | 58.59% |
| Fine | 12.28% | 12.47% | 22.60% | 1.53% | 45.65% |

The fixed and adaptive rules had identical mean production expenditures at this radius. The adaptive rule bought fewer calibration audits. Against immediate commitment the trade-off changes. Adaptive stopping used more calibration and planning time, then needed fewer trusted production labels. At radius 0.05 on fine tasks the first affordable plan returned 16 times, compared with eight for each alternative. A request that ends in abstention retains its costs. See [all cells](certified_run/results/cells.csv) and [paired differences with simultaneous intervals](certified_run/results/contrasts.csv).

### Earlier study designs and the 16-order incident results

| Question | Design | Evidence |
|---|---|---|
| When is a pairwise lower bound attainable? | Exact solution of the relaxation and comparison with the optimal common policy. 158 numerical checks and 16,870 ordered KL checks | [Proof](refinement/proposition.tex) and [verification](refinement/README.md) |
| When should the controller stop calibrating? | Adaptive, development-selected fixed and first-affordable rules, two resolutions and three radii. 1,152 requests, 863 returns, no returned bound exceeded | [Protocol and interpretation](certified_run/README.md) and [event audit](certified_run/verification.json) |
| Is the matrix estimate competitive on one coordinate? | Uniform gold, MultiPPI, AM-PPI and prediction-powered active testing (PPAT) on the same 64 worlds, plus pilot and allocation sensitivities. 512 primary scalar runs and 256 sensitivities | [Methods](estimation/README.md), [design](projection/README.md) and [contrasts](projection/analysis/summary.csv) |
| Which incidents should be checked? | A fixed population of 146 previously evaluated OpenRCA2 decisions per panel, 12 panels, 16 acquisition draws and three budgets. 5,184 primary requests and 1,152 sensitivities | [Protocol](recorded/README.md), [all outcomes](recorded/results/requests.csv) and [aggregate results](recorded/results/primary.csv) |
| What does verification add? | 19,008 dependent checks of locked estimates. The full 75% cap includes the initial purchases. 7,571 certificates were returned and 13 missed the radius | [Exact procedure](recorded/verification.py), [coverage and costs](recorded/results/certificate.csv) and [paired costs](recorded/results/joint_cost.csv) |

The matrix controller uses a supplied channel dictionary. At a cost of 9.45% of census its mean absolute error on the chosen coordinate was 0.002760. All four primary contrasts favored the projection at the 10% scalar cap. At 25%, only the uniform-gold contrast excluded zero. With a one-proxy pilot at 25%, PPAT had lower root mean squared error than the projection. The [independent solver](estimation/VALIDATED_MULTI.md) checked all 1,024 synthetic and 576 recorded MultiPPI continuous designs. Integer rounding is separate.

Uniform sampling gave the lowest observed mean absolute error for the incident error rate at 25% and 40%. The pilot-calibrated score led numerically at 60%, with an inconclusive difference from MultiPPI. Uncertainty sampling left the fewest incorrect individual decisions at each cap. These outcomes concern a fixed, previously examined pool and simulated prices. No additional telemetry was collected. Each historical training bank costs 4,600 units and the per-request table reports both new expenditure and expenditure including that bank.

## Published methods and their adaptations

[Source records](literature/SOURCES.md) identify two studies in each of the five venues. The article distinguishes adapting a mechanism to a fixed paid pool from replicating an entire original benchmark.

| Venue | Method tested | What the comparison measures |
|---|---|---|
| KDD | [CALM-TS](labeling/METHODS.md) | A calibrated gate on acquired model scores in place of live prompt probes |
| KAIS | [SALIENT](labeling/METHODS.md) | Balanced active selection with a charged pilot ensemble and a reduced model |
| TKDE | [CHASe](venues/tkde/README.md) | Prediction changes in three clients versus local margins under the same learner |
| TKDD | [Dual-view fusion](venues/tkdd/README.md) | Combining public attributes and purchased response scores versus either view at identical purchases |
| ICDM | [Cross-PPI corpus estimator](venues/icdm/README.md) | Cross-fitting versus uniform verification and pilot correction on identical label purchases |

In the earlier 16-order study the last three comparisons were exploratory additions after inspection of the primary results. Each contributed 576 focal evaluations. The [decision totals](venues/outcomes.csv) include the component controls and a replayed uncertainty reference. The ICDM [request table](venues/icdm/results/requests.csv) and [verification results](venues/icdm/results/audit_summary.csv) are separate. The same panel versions and randomizations recur across methods. Repetition measures acquisition variability conditional on the corpus.

## Reproduction

For the current extension follow the [CPU guide](extension/README.md). The replay and fresh acquisition commands below cover the earlier comparisons. Use a complete checkout of this branch with original line endings. Run these commands from the repository root on a CPU. The first uses only the Python standard library. It verifies the [file manifest](MANIFEST.sha256), checks all 110 compressed event files against their original [SHA-256 digests](LEDGERS.csv), reads every compressed stream to completion and reconstructs the reported totals. The manifest covers every file under this directory except itself.

```sh
python -B comparison/check.py
```

For numerical replay use CPython 3.12.16 and the [pinned packages](requirements.txt). The default command also regenerates the table sources. Use `--replay-ledgers` to recompute the matrix, scalar and incident analyses from saved observations, audit the paid responses, rerun 33 selected incident acquisitions, check the supplementary outcomes and run the [39 tests](TEST_RESULTS.txt). This writes intermediate results to a temporary directory and compares them with the archived outputs.

```sh
python -m pip install -r comparison/requirements.txt
python -B comparison/reproduce.py
python -B comparison/reproduce.py --replay-ledgers
```

For full acquisition replay use the command below. It writes to a new directory on a CPU host and checks the scientific results against the published tables. It rebuilds the logs with fresh clocks. Durations and checksums containing clocks will vary. To run only one part, append `--only incidents` or `--only matrix`.

```sh
python -B comparison/reproduce.py --fresh ../acquisition-rerun
python -B comparison/refinement/verify.py --output ../frontier-rerun
```

The [single-root source ZIP](paper/KAIS_manuscript_sources.zip) builds the article. [Online Resource 1](paper/ESM_1.pdf) is byte-identical to the technical supplement. The article sources in [paper](paper/) override files with matching names in [the original manuscript directory](../manuscript/). The build uses a temporary directory and alternates pdfLaTeX passes on both documents with BibTeX after the first pass. Use a complete TeX installation with the dependencies in the supplied preamble and choose a new output directory. It then builds each document independently from the editable ZIP. The [build report](paper/build_report.json) records the published PDF hashes and reference checks.

```sh
python -B comparison/paper/build.py ../article-build
```
