# Verification of the revised article and Online Resource 1

20 December 2026

[Article](../comparison/paper/manuscript.pdf) · [Online Resource 1](../comparison/paper/ESM_1.pdf) · [Article sources](../comparison/paper/KAIS_manuscript_sources.zip) · [Both source documents](../comparison/paper/KAIS_sources.zip) · [Results by comparator](../comparison/extension/RESULTS.md) · [Literature](../comparison/literature/SOURCES.md)

## Reading the evidence

The main contribution is the exact price of recovering a masked target with an error limit in each world. The pairwise price remains attainable with a common purchase plan if the terminal decision can depend on the pair. Without that information, a single rule can cost arbitrarily more. The controller for a matrix target has a conditional error bound. The optimality result concerns the masked experiment.

| Question | Evidence | Interpretation |
|---|---|---|
| Are the two strict gaps numerical artifacts? | Article Table 1 and [Supplement §S2.8](../comparison/paper/strict_gaps.tex) | Exact costs of 980/123 and 52/3 exceed 50/9 and 84/5. Rational checks enumerate 24 signatures and check 158 common plans. |
| Do fixed limits lose because they were selected with the old bound? | [Supplement §S7.3](../comparison/extension/retune/section.tex) | At radius 0.10 and cap 25%, 16 new development worlds selected limits 56 and 64 per client. Adaptive stopping was cheaper in all 64 fresh paired worlds at each resolution. All 384 test requests returned within their bounds. Mean relative savings were 10.41% and 4.70%. The fine comparison repeats the same fixed policy. |
| Is the audit ranking decisive? | Article Table 3 and [full grid](../comparison/extension/matrix/results/contrasts.csv) | At these settings EffECXtive tied on coarse costs and its fine cost interval relative to adaptive included zero. At radius 0.05 and cap 10%, first affordable served 16 fine requests versus six for adaptive. |
| Does the result transfer? | Article Tables 4 and 5 | On the one digit split, charging training and pilot labels reversed the learned-source cost comparison. Shared batch errors produced seven misses in 64 draws. The dictionary pilot led on single-coordinate error. |
| Does cross-fitting explain the lowest incident error? | Article Table 6 and [expanded paired analysis](../comparison/extension/incidents/simple/results/mae_contrasts.csv) | Difference led at the first and last caps, regression at the middle cap. None of the nine intervals among those and finite-population Cross-PPI excluded zero. These controls were chosen after inspection. Uncertainty sampling led all 24 classification comparisons. |

## Checks performed

- Reacquired all 288 development requests and 384 test requests for the new limit comparison on CPU. The choice of limits, decompressed request records, all result files and paired intervals matched. Wall clocks are specific to a run.
- Replayed all six other extension panels from the existing evidence. All 40 extension tests passed. This included reusing identical uniform purchases for the two added estimators and checking all 25,344 rate estimates and 152,064 dependent follow-up checks. Repeated orders do not increase the number of incidents.
- Replayed the earlier comparison from saved events, including 33 selected acquisition runs, 39 tests and 2,880 score-equation checks. All 110 compressed event files matched their original hashes and decompressed to completion. The [manifest](../comparison/MANIFEST.sha256) covers 439 files plus the manifest itself as a separate file.
- Matched 158 numerical entries in Tables 3–6 against the result records, in both the modular manuscript and the flat TeX archive. The [verification script](verify_comparison.py) also compares the article-only archive against its counterpart in the two-document source archive.
- Built the article and supplement twice from clean directories with matching PDF, BibTeX output and source archive bytes on this installation. The article-only ZIP also independently built the identical PDF. The 39-page article contains 47 references and the 118-page supplement contains 27. The [build checks](../comparison/paper/build_report.json) found no unresolved references, duplicate labels, missing characters or overfull boxes. The two supplement filenames contain the same bytes.

## Reproduction

Use the [CPU instructions](../comparison/extension/README.md) from a checkout of this revision. The saved-event and fresh acquisition commands have different purposes. To reproduce only the two-stage limit selection from scratch, run the following with the pinned numerical packages and an unused output path.

~~~sh
python -B comparison/extension/replay.py ../new-selection --fresh --workers 3 --panels retune
python -B comparison/refinement/verify_gaps.py
python -B publication/verify_comparison.py
~~~

## File identities

| File | SHA-256 |
|---|---|
| manuscript.pdf | 770c084d92768d9f4879666fe18d366bfbc5d434f86a965f349df76ef35e20fb |
| ESM_1.pdf | 0f2b8fb328683bab95216c5dfc79530436569874b69c63a6ae0d4c4137659def |
| KAIS_manuscript_sources.zip | 91d3782187a1cfcfdc3d2534acbb4550cba5b9e8bb8fb5091cdc98dc94ab51e3 |
| KAIS_sources.zip | a819168dc9b0ad6ad6268c1c3988a1f887e6109c561578f329f09ccdd909f8d3 |
| MANIFEST.sha256 | e1b209966f766c3dc249c274d445b8c0fb63266a374e0883bf6e2ddf6d9d1db5 |
