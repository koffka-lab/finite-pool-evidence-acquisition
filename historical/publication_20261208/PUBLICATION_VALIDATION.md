# Public-release document validation

The article and complete technical supplement were rebuilt after restoring the saved minor-revision research package. This restoration changes publication links and availability statements only. No experiment was rerun, model refitted, policy retuned, scientific result changed, or mixed outcome removed.

## Results

The four-pass Tectonic build completed successfully. The article has 35 pages and the supplement has 79 pages. The final logs contain no errors, overfull boxes, undefined references, undefined citations or missing-character warnings. Every PDF page contains extractable text, and neither PDF contains unresolved `??` markers.

All versioned cross-document links point to the `kais-2026-12-08` raw PDFs. Every cross-document fragment resolves to a named destination in its target PDF. The article also links to the public repository, release page and both original refit archives.

Rendered article pages 1, 2 and 30–32 and supplement pages 1–2 were inspected. The added text and links are legible, with no clipping or overlapping content. Existing underfull-box warnings do not produce visible defects on these pages.

All 401 protected scientific files match the preserved baseline byte for byte. All 10 frozen calibration source hashes match their protocol. Exactly the five authorized manuscript source files changed: `preamble.tex`, `manuscript.tex`, `supplement.tex`, `revision_declarations.tex` and `revision_reproducibility.tex`. The computational-assistance declaration is unchanged.

## File identities

- Article SHA-256: `c1783779634bc0397940e652f18bbfb739b06d91941a6823b642fa94cfd30fb2`.
- Supplement SHA-256: `49ac7cde70cfd0da581a615451caf5c571888819a4a87af04ac79676d06bb61e`.

The detailed audit is in `public_pdf_validation.json`; all external PDF annotations are listed in `pdf_external_annotations.json`. These are local document checks. Public repository, tag, release and download availability must be verified separately after upload.
