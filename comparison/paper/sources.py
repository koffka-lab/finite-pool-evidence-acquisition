"""Resolve the two TeX roots and make a flat, offline, reproducible source archive."""
import re
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'manuscript'
KEYS = {
    'fang2026openrca2': ('Fang et al.', '2606.27154'),
    'brawand2026ampppi': ('Brawand et al.', '2605.08429v2'),
    'luo2024fedppi': ('Luo et al.', '2409.01730v1'),
    'chernozhukov2026designbased': ('Chernozhukov et al.', '2611.39336v1'),
}
def cite(m):
    # KAIS asks for unpublished papers to appear in text only.
    keys = m[1].split(',')
    published = [k for k in keys if k not in KEYS]
    parts = [r'\cite{'+','.join(published)+'}'] if published else []
    for k in keys:
        if k in KEYS:
            author, preprint = KEYS[k]
            parts.append('('+author+r', \href{https://arxiv.org/abs/'+preprint+'}{arXiv '+preprint+'})')
    return ' '.join(parts)

def resolve(name):
    if name.startswith('../comparison/'):
        path=(OLD/name).resolve()
    elif (HERE/name).is_file() and Path(name).suffix=='.tex':
        path=HERE/name
    elif name=='new.bib':
        path=HERE.parent/'literature'/name
    else:
        path=OLD/name
    if not path.is_file() or not path.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError(path)
    return path

# Earlier article sections now appear in this supplement. Keep the archived
# inputs untouched and resolve their prose references in the current edition.
SUPPLEMENT_EDITS = {
    'tables/novelty_prediction_summary.tex': [
        (r'Supplement~\ref{S-sec:revision-joint-ppssl}',
         r'Tables~\ref{tab:revision-joint-ppssl-all} and~\ref{tab:novelty-prediction-components}'),
    ],
    'supplement_sections/revision_certified_proof.tex': [
        ('main-eq:revision-covariance-rectifier', 'eq:revision-covariance-rectifier'),
    ],
    'supplement_sections/novelty_calibration_details.tex': [
        ('described in the main paper', r'described in Section~\ref{sec:novelty-calibration-stopping}'),
        ('executing only epoch zero', 'executing only the first epoch'),
    ],
    'supplement_sections/novelty_revision_prediction_extension.tex': [
        ('These findings and all original secondary budgets remain in the supplement.\n'
         'The supplement also reports dictionary misspecification and unsignaled\n'
         'drift experiments, which characterize sensitivity to departures from the\n'
         'supplied channel model.',
         r'Section~\ref{app:recorded-sensitivities} reports the secondary budgets. '
         r'Sections~\ref{sec:drift-results} and~\ref{sec:stress-results} examine '
         'reliability changes and departures from the supplied channel model.'),
    ],
    'supplement_sections/novelty_revision_recorded_extension.tex': [
        ('The supplement gives the full proof and the\nresidual-aware numerical bound.',
         r'Section~\ref{sec:shared-semantic-anchor} gives the proof and the '
         'numerical bound that accounts for solver residuals.'),
        ('seed comparisons for the two selectors are retained in the supplement.',
         'seed comparisons for the two selectors are retained in the research archive.'),
    ],
    'supplement_sections/recorded_transfer_methods.tex': [
        ('The article keeps\nthe unchanged RE1 outcomes and their original multiplicity adjustment.',
         r'Section~\ref{sec:frozen-native-transfer-results} reports the RE1 outcomes '
         'with their original multiplicity adjustment.'),
    ],
    'supplement_sections/structural_results.tex': [
        ('The supplementary tables therefore report', 'The archived resource tables report'),
    ],
    'supplement_sections/noisy_results.tex': [
        ('The supplementary resource tables', 'The archived resource tables'),
        (r'Appendix~\ref{app:certificate-informativeness}', r'Section~\ref{app:certificate-informativeness}'),
    ],
    'supplement_sections/tables/noisy_drift_table.tex': [
        ('Paired uncertainty is reported in the text and supplementary tables.',
         'The text reports paired uncertainty intervals.'),
    ],
    'supplement_sections/recorded_transfer_results_current.tex': [
        (r'Appendix~\ref{app:recorded-sensitivities}', r'Section~\ref{app:recorded-sensitivities}'),
    ],
}

def sources():
    files={}
    def figure(m):
        if m[2] in files: return m[0]
        image=resolve(m[2])
        if files.setdefault(image.name,image.read_bytes())!=image.read_bytes():
            raise ValueError(image.name)
        return m[1]+'{'+image.name+'}'
    def expand(name,ancestors=()):
        if name in ancestors: raise ValueError(name)
        src=resolve(name).read_text()
        for before, after in SUPPLEMENT_EDITS.get(name, ()):
            if before not in src:
                raise ValueError(f'Stale supplement edit in {name}: {before}')
            src=src.replace(before,after)
        def sub(m):
            key=m[1].removesuffix('.tex')+'.tex'
            return expand(key,ancestors+(name,)).rstrip()
        src=re.sub(r'\\input\{([^}]+)\}',sub,src)
        src=re.sub(r'(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}',figure,src)
        src=re.sub(r'\\cite\{([^}]+)\}',cite,src)
        for refs in re.findall(r'\\bibliography\{([^}]+)\}',src):
            for key in refs.split(','):
                files[key+'.bib']=resolve(key+'.bib').read_bytes()
        return src
    for key in ['manuscript.tex','supplement.tex']:
        files[key]=expand(key).encode()
    for pattern in ('*.bst','*.cls','*.sty'):
        for f in OLD.glob(pattern):
            files[f.name]=f.read_bytes()
    return files

def pack(out):
    with ZipFile(out,'x') as z:
        for key, data in sorted(sources().items()):
            entry=ZipInfo(key,(2026,12,20,12,0,0))
            entry.external_attr=0o100644 << 16
            z.writestr(entry,data,compress_type=ZIP_DEFLATED,compresslevel=9)


def standalone(out, stage):
    """Replace cross-document links with their checked numbers for journal builds.

    A journal may run only one TeX root. Do not rely on shipping .aux files.
    The repository's editable modular inputs retain symbolic cross-references.
    """
    files = sources()
    for name, other in (("manuscript", "supplement"), ("supplement", "manuscript")):
        key = name + ".tex"
        src = files[key].decode()
        remote = re.search(r'\\externaldocument\[([^]]+)\]\{([^}]+)\}\[([^]]+)\]', src)
        if not remote or remote[2] != other:
            raise ValueError(name)
        aux = (stage/(other+".aux")).read_text()
        labels = dict(re.findall(r'(?m)^\\newlabel\{([^}]+)\}\{\{([^{}]+)\}', aux))
        prefix, _, url = remote.groups()
        def link(m):
            value = labels[m[2]]
            display = r'\textup{('+value+')}' if m[1]=='eqref' else value
            return r'\href{'+url+'}{'+display+'}'
        src = src.replace(remote[0], "% Cross-document numbers refer to the accompanying PDF edition.")
        src, n = re.subn(r'\\(eqref|ref)\{'+re.escape(prefix)+r'([^}]+)\}', link, src)
        if not n:
            raise ValueError("No companion references in "+key)
        files[key] = src.encode()
    with ZipFile(out, 'x') as z:
        for key, data in sorted(files.items()):
            entry=ZipInfo(key,(2026,12,20,12,0,0))
            entry.external_attr=0o100644 << 16
            z.writestr(entry,data,compress_type=ZIP_DEFLATED,compresslevel=9)
