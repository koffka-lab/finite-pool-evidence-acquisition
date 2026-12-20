# Fitting fixed audit limits under centered production

This sensitivity experiment asks how adaptive stopping compares with a fixed per-client audit limit fitted under the same centered production certificate. The previous evaluations motivated the question. We saved [the design](design.json) and [input checksums](design.sha256) locally before running any of these new worlds. These files document the protocol and its dependencies. They are not an external preregistration.

## Design and execution

We used the [matrix acquisition code](../matrix/run.py) and its [parent protocol](../../certified_run/protocol.json) at radius 0.10, cap 25% of the world-specific trusted census and epoch zero. Each request starts from an empty paid bank. The fixed rule uses the adaptive information ranking, retaining the audit spending threshold and minimum gain. Its per-client limit is a maximum. The adaptive rule additionally uses its two original stopping tests. All policies retain the competing trusted allocation and the 0.02 production allowance.

The development seeds are 873610001 through 873610016. For each resolution we evaluated limits from 0 to 64 in steps of eight. We maximized development returns, then minimized mean expenditure in percent of census over all development requests, then preferred the lower limit. The acquisition script wrote [the selected limits](records/selection.json) and digests of the design and development requests before submitting any test job. The 64 test seeds are 873620001 through 873620064. The original matrix seed offsets, indexed potential reports and common sampling streams pair policies within each world. Cached mode reuses deterministic calculations and world-specific provider outcomes with fresh ledgers, as in the [matrix study](../matrix/README.md).

The two stages contain 288 development and 384 test requests. Every request returned, and none exceeded its quoted radius. In test world 873620052 the three fine-task runs all excluded one true channel. They returned the same matrix with error 0.03793 against a radius of 0.09976. Changes in the source law or in the distribution of synthetic worlds are outside this comparison.

## Test costs

| Task | Adaptive | Selected fixed limit | Selected cost | Limit 64 cost | Selected minus adaptive and approximate simultaneous 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coarse | 1.022% | 56 | 1.141% | 1.114% | 0.1187 [0.0609, 0.1765] |
| Fine | 3.771% | 64 | 3.957% | 3.957% | 0.1859 [0.1737, 0.1981] |

The last column is in census percentage points. Adaptive saved 10.41% and 4.70% relative to the selected rules. All 64 paired differences favored adaptive for each task. The two fixed fine-task runs use the same policy and paid events, so they provide one comparison with adaptive. For coarse tasks the 56-audit limit saved 0.0165 points in audit charges against 64. In worlds 873620015, 873620024 and 873620052 it used trusted production on one extra client. The resulting mean increase in production cost across the 64 worlds was 0.0432 points.

[The analysis](analyse.py) pairs all three contrasts per resolution within each test world. It resamples 64 whole worlds 20,000 times with seed 873629999 and uses one maximum absolute standardized deviation across the six planned contrasts. It subtracts each observed mean difference and divides by the bootstrap standard deviation with one degree of freedom removed. The 95th percentile was 2.40348. The fine selected and fixed-64 contrast is identically zero, so it has no estimated interval. The remaining five intervals include two equal fine-task comparisons. Inference conditions on the fitted limits. It does not include variability from repeating the development stage.

## Replay and checks

Run from this directory with Python 3.12.16 and the [pinned packages](../../requirements.txt). These commands check the input hashes, reconstruct selection and every summary from the compact records, and cross-check the two implementations of the bootstrap calculation. The second command also verifies the timing ledger and printed results. The optional third command reacquires the first world of each stage with the original provider and calibration recursion, bypassing the two simulation caches.

~~~sh
python -B analyse.py
python -B verify.py
python -B verify.py --direct-check
~~~

For a complete three-worker CPU replay, choose new output directories. The acquisition script refuses to overwrite a previous run. The verification compares decompressed request files, avoiding differences between compression libraries. Runtime measurements vary between machines.

~~~sh
python -B acquire.py /tmp/retune-records --workers 3
python -B verify.py --records /tmp/retune-records
python -B analyse.py --records /tmp/retune-records --output /tmp/retune-results
~~~

The original run used three workers with one BLAS thread each on an Intel Xeon Platinum 8573C. [CPU metadata](records/cpu.json) and [per-world timings](records/timings.csv) record 69.32 development and 272.18 test worker CPU seconds. Total elapsed acquisition time was 116.92 seconds. CPU sums measure time inside the individual world jobs. They exclude parent-process analysis and startup.

## Record map

- [Development requests](records/development.csv.gz) and [test requests](records/test.csv.gz) use the original matrix compact format with extra stage, rule and limit fields. The adaptive limit field is blank. Each row stores the bill, per-client source and count information, coverage diagnostics, variance and tail terms, and target, estimate and paid-event digests.
- [Development grid](results/development.csv) and [test cells](results/test.csv) include costs, returns, errors and exclusions. [Paired contrasts](results/contrasts.csv) give the first policy minus the second. Relative savings use the first policy's mean cost as denominator. [Bootstrap metadata](results/bootstrap.json) records the common critical value.
- [Supplement section](section.tex) reports the comparison. The limits apply to one radius, cap and class of audit schedules.
