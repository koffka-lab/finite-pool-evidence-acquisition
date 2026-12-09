"""Create and verify the flat KAIS/Snapp manuscript upload from this checkout."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile

import fitz

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / 'manuscript'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deliverables', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Choose a new empty preparation directory.')
    out.mkdir(parents=True, exist_ok=True)
    stage = out / 'flat_source'
    stage.mkdir()
    included = []

    def expand(path, stack=()):
        path = path.resolve()
        if path in stack:
            raise ValueError('Cyclic TeX input: ' + str(path))
        included.append(str(path.relative_to(ROOT)))
        text = path.read_text()
        def replacement(match):
            child = M / match.group(1)
            if not child.suffix:
                child = child.with_suffix('.tex')
            expanded = expand(child, stack + (path,))
            return expanded[:-1] if expanded.endswith('\n') else expanded
        return re.sub(r'\\input\{([^}]+)\}', replacement, text)

    master = expand(M / 'manuscript.tex')
    master = master.replace('../figures/novelty_exact_frontier.pdf', 'Fig1.pdf')
    assert r'\input{' not in master
    assert '../figures/' not in master
    (stage / 'manuscript.tex').write_text(master)
    for name in ('sn-jnl.cls', 'sn-basic.bst', 'supplement.aux'):
        shutil.copy2(M / name, stage / name)
    assert r'\@input' not in (stage / 'supplement.aux').read_text()
    for name in re.search(r'\\bibliography\{([^}]+)\}', master).group(1).split(','):
        shutil.copy2(M / (name + '.bib'), stage / (name + '.bib'))
    shutil.copy2(ROOT / 'figures/novelty_exact_frontier.pdf', stage / 'Fig1.pdf')
    clean = out / 'clean_build'
    shutil.copytree(stage, clean)
    command = ['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'manuscript.tex']
    with (out / 'clean_build.log').open('w') as stream:
        result = subprocess.run(command, cwd=clean, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit('Clean pdfLaTeX build failed: ' + str(out / 'clean_build.log'))
    log = (clean / 'manuscript.log').read_text()
    issues = re.findall(r'^.*(?:Overfull|undefined references|undefined citations|Citation .* undefined|Reference .* undefined|Missing character|^! ).*$', log, re.M | re.I)
    if issues:
        raise SystemExit('Build issues: ' + '\n'.join(issues))
    reference = fitz.open(M / 'manuscript.pdf')
    built = fitz.open(clean / 'manuscript.pdf')
    ref_text = '\n'.join(p.get_text() for p in reference)
    build_text = '\n'.join(p.get_text() for p in built)
    assert ' '.join(ref_text.split()) == ' '.join(build_text.split()), 'Content differs from the repository article.'
    assert len(reference) == len(built)
    assert '??' not in build_text
    assert (clean / 'manuscript.bbl').read_bytes() == (M / 'manuscript.bbl').read_bytes()
    for name in ('manuscript.pdf', 'manuscript.bbl'):
        shutil.copy2(clean / name, stage / name)
    (stage / 'README.txt').write_text(
        'Certified Evidence Acquisition with Cost-Aware Semantic Calibration\n'
        'Koffka Khan | Knowledge and Information Systems | 9 December 2026\n\n'
        'Main source: manuscript.tex\n'
        'Compile with: latexmk -pdf manuscript.tex\n'
        'All source dependencies are in this directory. Fig1.pdf is the vector figure.\n'
        'supplement.aux supplies external labels linked to the public supplement PDF.\n'
        'Keep supplement.aux when compiling; the supplement body is hosted separately.\n'
        'Upload the cover letter separately in the submission portal.\n\n'
        'Research release:\n'
        'https://github.com/koffka-lab/finite-pool-evidence-acquisition/releases/tag/kais-2026-12-09\n'
    )
    (stage / 'SHA256SUMS.txt').write_text(''.join(digest(p) + '  ' + p.name + '\n' for p in sorted(stage.iterdir()) if p.is_file()))
    args.deliverables.mkdir(parents=True, exist_ok=True)
    zip_path = args.deliverables / 'KAIS_Certified_Evidence_Acquisition_Submission_20261209.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for p in sorted(stage.iterdir()):
            archive.write(p, p.name)
    with zipfile.ZipFile(zip_path) as archive:
        assert not archive.testzip()
        assert all('/' not in n for n in archive.namelist())
    receipt = {
        'passed': True,
        'journal': 'Knowledge and Information Systems',
        'checked_date': '2026-12-09',
        'upload_layout': 'Single flat directory with one expanded master TeX source',
        'source_files_inlined': included,
        'upload_files': sorted(p.name for p in stage.iterdir()),
        'compiled_with': command,
        'isolated_build_exit_code': result.returncode,
        'pdf_pages': len(built),
        'normalized_extracted_text_matches_repository_article': True,
        'line_wrap_variations_only': ref_text != build_text,
        'bibliography_matches_repository_article': True,
        'unresolved_references_or_citations': False,
        'layout_errors_in_log': issues,
        'zip_filename': zip_path.name,
        'zip_sha256': digest(zip_path),
        'article_sha256': digest(M / 'manuscript.pdf'),
        'isolated_article_sha256': digest(clean / 'manuscript.pdf'),
    }
    (ROOT / 'publication/main_submission_validation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    (out / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
