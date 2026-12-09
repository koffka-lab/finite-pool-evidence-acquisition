# Cover letter source

`cover_letter_content.json` contains the editable letter. `build_cover_letter.py` generates the one-page PDF with embedded Liberation Serif fonts and checks its page count and text bounds.

Install the packages in `requirements.txt` and the Liberation Serif font family, then run:

```bash
python build_cover_letter.py
```

The script writes `KAIS_Cover_Letter_Novelty_and_Contributions.pdf`, a rendered proof, extracted text and a verification record in this directory. Copy the approved PDF to `../Cover_Letter.pdf` when updating the submission copy. Keep temporary rendering files out of Git unless needed to document a substantive issue.

The 9 December 2026 letter replaces the earlier brief cover letter on the current branch. The published research release retains its original files.
