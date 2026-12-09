"""Check the edited documents, source preservation and public cross-references."""
from pathlib import Path
from urllib.parse import urlsplit, unquote
import argparse
import hashlib
import json
import re

import fitz
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    protected = json.loads((baseline / 'minor_revision/frozen_science_audit.json').read_text())['protected_paths']
    editorial_proofs = [n for n in protected if n.startswith('manuscript/') and n.endswith('.tex')]
    code_data = [n for n in protected if n not in editorial_proofs]
    assert all(sha(ROOT / n) == sha(baseline / n) for n in code_data)
    freeze = json.loads((ROOT / 'novelty/calibration_stopping/protocol_frozen.json').read_text())['source_hashes']
    assert all(sha(ROOT / n) == value for n, value in freeze.items())
    changed = []
    table_count = 0
    for path in (ROOT / 'manuscript').rglob('*.tex'):
        previous = baseline / path.relative_to(ROOT)
        if not previous.exists():
            continue
        old, new = previous.read_text(), path.read_text()
        if old != new:
            changed.append(str(path.relative_to(ROOT)))
        pattern = r'\\begin\{(?:tabular|tabularx|longtable)\}.*?\\end\{(?:tabular|tabularx|longtable)\}'
        a, b = re.findall(pattern, old, re.S), re.findall(pattern, new, re.S)
        if path.name == 'revision_procedure_scope.tex':
            a = [x.replace('Same certified output or explicit failure.', 'Same certified output or abstention.') for x in a]
        assert a == b, str(path)
        table_count += len(a)
    proof_paths = editorial_proofs
    math_pattern = r'\$\$.*?\$\$|(?<!\\)\$[^$]*?(?<!\\)\$|\\\[.*?\\\]|\\begin\{(?:equation\*?|align\*?|gather\*?)\}.*?\\end\{(?:equation\*?|align\*?|gather\*?)\}'
    for name in proof_paths:
        assert re.findall(math_pattern, (ROOT / name).read_text(), re.S) == re.findall(math_pattern, (baseline / name).read_text(), re.S), name
    issues = {}
    docs = {name: fitz.open(ROOT / 'manuscript' / (name + '.pdf')) for name in ('manuscript', 'supplement')}
    destinations = {name: set(PdfReader(ROOT / 'manuscript' / (name + '.pdf')).named_destinations) for name in docs}
    links, broken, stats = [], [], {}
    for name, document in docs.items():
        log = (ROOT / 'manuscript' / (name + '.log')).read_text()
        issues[name] = re.findall(r'^.*(?:Overfull|undefined references|undefined citations|Citation .* undefined|Reference .* undefined|Missing character|^! ).*$', log, re.M | re.I)
        text = '\n'.join(page.get_text() for page in document)
        assert '??' not in text
        assert 'They do not establish practical' not in text
        assert 'Finite-pool evidence acquisition: attainable costs' not in text
        assert 'XXXXX' not in text
        assert all(page.get_text().strip() for page in document)
        for page_no, page in enumerate(document, 1):
            for link in page.get_links():
                uri = link.get('uri')
                if not uri:
                    continue
                links.append({'document': name, 'page': page_no, 'uri': uri})
                if 'raw.githubusercontent.com/koffka-lab/finite-pool-evidence-acquisition/' in uri:
                    assert '/kais-2026-12-09/manuscript/' in uri
                    parsed = urlsplit(uri)
                    target = Path(parsed.path).stem
                    fragment = unquote(parsed.fragment).removeprefix('nameddest=')
                    if fragment and fragment not in destinations[target]:
                        broken.append(uri)
        stats[name] = {'pages': len(document), 'sha256': sha(ROOT / 'manuscript' / (name + '.pdf')), 'pdf_title': document.metadata['title'], 'all_pages_extractable': True}
    assert not broken, broken
    assert not any(issues.values()), issues
    cover = fitz.open(ROOT / 'submission/Cover_Letter.pdf')
    assert len(cover) == 1
    audit = {
        'passed': True,
        'scope': 'Title, professional prose and KAIS submission packaging; scientific code and saved outcomes preserved.',
        'changed_manuscript_sources': changed,
        'protected_scientific_files': len(code_data),
        'protected_scientific_files_unchanged': True,
        'proof_sources_with_editorial_changes': proof_paths,
        'proof_mathematical_expressions_preserved': True,
        'calibration_frozen_source_files': len(freeze),
        'calibration_source_hashes_match': True,
        'table_blocks_preserved': table_count,
        'table_editorial_exception': 'One procedural output label changed from explicit failure to abstention; numerical tables are unchanged.',
        'new_experiments': 0,
        'build': json.loads((ROOT / 'novelty/build_logs/build_receipt.json').read_text()),
        'final_log_issues': issues,
        'documents': stats,
        'cross_document_fragments_resolve': True,
        'cover_letter_pages': len(cover),
        'visual_inspection': 'recorded separately in publication/visual_review.json',
    }
    (ROOT / 'publication/public_pdf_validation.json').write_text(json.dumps(audit, indent=2) + '\n')
    (ROOT / 'publication/pdf_external_annotations.json').write_text(json.dumps(links, indent=2) + '\n')
    print(json.dumps({'passed': True, 'changed_sources': len(changed), 'protected_scientific_files': len(code_data), 'table_blocks': table_count, 'documents': stats}, indent=2))


if __name__ == '__main__':
    main()
