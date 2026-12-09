"""Create portable table inputs with explicit, authenticated CV compaction.

CV compaction preserves every candidate's selection criteria, full recipe,
alias equality relation and every unique optimizer cost. It omits diagnostics
not used in these tables. Final predictions, truth and original commits retain
their original bytes. This is not a byte-restoration archive for full CV.
"""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def compact(record):
    aliases={}
    def signature(xs):
        return [aliases.setdefault(x,len(aliases)) for x in xs]
    def endpoint(row):
        result={k:row[k] for k in ('config','recipe_key','eligible','tariff') if k in row}
        result['metrics']={k:v for k,v in row['metrics'].items() if k not in ('namespace_names','namespace_means')}
        if 'alias_signature' in row:result['alias_signature']=signature(row['alias_signature'])
        if 'fit_diagnostics' in row:
            result['fit_diagnostics']=[{k:d[k] for k in ('reused','fit_cost','optimization','effective_correction_norm') if k in d} for d in row['fit_diagnostics']]
        return result
    result={k:record[k] for k in ('job','elapsed_seconds','fit_count','reuse_count','folds','source_bank_receipts','standalone_tariff')}
    result['endpoints']=[endpoint(row) for row in record['endpoints']]
    result['selectors']={key:endpoint(row) for key,row in record['selectors'].items()}
    result['selection_audit']={'admitted_count':record['selection_audit']['admitted_count']}
    result['derivation']='Complete candidate recipe/criteria and alias equality; cost diagnostics retained; unused CV fields omitted.'
    result['alias_equivalence_classes']=len(aliases)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--branch',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();src=args.branch;args.output.parent.mkdir(parents=True,exist_ok=True)
    manifest={};prefix='original_openrca2/'
    with zipfile.ZipFile(args.output,'w',compression=zipfile.ZIP_LZMA) as z:
        ps=[src/'SAVED_FRESH_RUNNER_AUDIT.json',src/'results/CV_SELECTION.json']
        for phase in ('final','score'):
            ps += [p for p in (src/'results'/phase).rglob('*') if p.is_file() and p.name in ('record.json','arrays.npz','COMMITTED.json')]
        for p in sorted(ps):z.write(p,prefix+str(p.relative_to(src)))
        for d in sorted((src/'results/cv').iterdir()):
            if not d.is_dir():continue
            commit=json.loads((d/'COMMITTED.json').read_text())
            original=sha(d/'record.json');assert original==commit['files']['record.json']
            value=compact(json.loads((d/'record.json').read_text()));payload=encode(value)
            receipt={'schema':'explicit-cv-table-input-compaction-v1',
                'original_record_sha256':original,'original_commit_sha256':sha(d/'COMMITTED.json'),
                'derived_record_sha256':hashlib.sha256(payload).hexdigest(),
                'export_source_sha256':sha(Path(__file__)),
                'preserved':'All recipe identities, selection criteria, alias-equivalence relations, optimizer CPU/wall/counts and radius norm diagnostics.',
                'omitted':'Unused normalizers, individual objective/gradient residuals, variance decompositions, full namespace vectors and CV probability arrays; available in original frozen archive.'}
            path=prefix+str(d.relative_to(src))+'/'
            z.writestr(path+'record.json',payload)
            z.write(d/'COMMITTED.json',path+'COMMITTED.json')
            z.writestr(path+'DERIVED.json',encode(receipt))
            manifest[d.name]=receipt
        z.writestr('DERIVATION_MANIFEST.json',encode(manifest))
        z.writestr('README.txt','Portable inputs for major-revision table replay. Final predictions and TEST score records retain their original bytes. CV records are explicitly compacted; DERIVED.json maps each to its original authenticated record and documents omissions. Alias hashes are replaced with equality-preserving integer identifiers within each job. Every candidate recipe/criterion and all fit costs needed by the analysis remain. The archive is read directly without extraction and is not a full historical byte-restoration package.\n')
    print(json.dumps({'archive':str(args.output),'bytes':args.output.stat().st_size,'sha256':sha(args.output),'jobs':len(manifest)},indent=2))


if __name__=='__main__':main()
