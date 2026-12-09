# Project workflow

The owner designated this GitHub repository as the working source for this paper on 9 December 2026. Retrieve project files from this repository and its releases, perform work in a temporary checkout, and return completed work to GitHub.

- Start from the latest `main` branch and read `README.md` and the relevant study README before editing or running an experiment.
- Preserve the published research release `kais-2026-12-09`. Make later changes as new commits and, when needed, new releases.
- Keep manuscript sources, editable submission documents, analysis code, configurations and documentation in Git. Put large data and result archives in release assets and record their SHA-256 checksums.
- Use the documented saved-result replay commands when reproducing existing tables. Put newly generated results in a new directory with the commands, environment, seeds and configurations required to reproduce them. Preserve the original frozen experiment records.
- Store completed production files in GitHub. Do not create additional persistent ChatGPT copies of this project's files unless the owner explicitly requests them. Use temporary local files for execution and return GitHub links for completed deliverables.
- Before removing a saved copy, verify that its contents are preserved in the repository or a release asset. The archive manifest at `preservation/KAIS_Saved_File_Archive_20261209_Manifest.json` records the original saved versions migrated during the 9 December cleanup.

The paper's title is **Certified Evidence Acquisition with Cost-Aware Semantic Calibration**. Earlier major, novelty and minor revisions are preserved as historical records; the current submission materials are identified in `README.md`.
