# Historical gold comparison

Run from the project root in the pinned CPU environment. The output path must be new.

~~~sh
python -B comparison/extension/history/gold.py ../gold-replay
diff -r comparison/extension/history/results ../gold-replay
~~~

The program generates all 160 historical worlds with their original configurations. It checks earlier target hashes when present and uses the paid provider to buy the prespecified gold designs. The historical comparators are archived results from certified/confirmation_metrics/all_rows.json, novelty/calibration_stopping/confirmation/all_rows.json and comparison/certified_run/results/requests.csv. Each policy is separately evaluated. A deferred decision spends nothing, a retained estimate keeps the original bill and sampling digest, and the epoch is zero-based. Every summary includes abstentions in the mean bill. Error and cost differences against the historical controller use jointly served requests for the historical error and the contrast. The new method's own error uses its full return set. The same world can recur across radii and designs. See the supplement for the four designs and the exact concentration argument.
