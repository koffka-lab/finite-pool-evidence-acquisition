"""Package the bounded manuscript revision and authenticate unchanged science."""
from pathlib import Path
import hashlib,json,re,shutil,zipfile
from datetime import datetime,timezone
import fitz
ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/dev/shm/KAIS_Novelty_Revision_Research_Package_20261208')
STAGE=Path('/dev/shm/KAIS_Minor_Revision_Research_Package_20261208')
SOURCE=Path('/dev/shm/Khan_Finite_Pool_Evidence_Minor_Revision_Source_20261208')
DELIVERY=Path('/workspace/scratch/cf9398e3528c/deliverables')
TITLE='Finite-pool evidence acquisition: attainable costs and paid semantic calibration'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text((json.dumps(x,indent=2) if not isinstance(x,str) else x).rstrip()+'\n')
def closure():
    m=ROOT/'manuscript';todo=[m/'manuscript.tex',m/'supplement.tex'];seen=set()
    while todo:
        p=todo.pop().resolve()
        if p in seen:continue
        if not p.is_file():raise FileNotFoundError(p)
        seen.add(p);s=p.read_text()
        for n in re.findall(r'\\(?:input|include)\{([^}]+)\}',s):
            q=m/n;todo.append(q if q.suffix else q.with_suffix('.tex'))
        for group in re.findall(r'\\bibliography\{([^}]+)\}',s):
            for n in group.split(','):seen.add((m/(n+'.bib')).resolve())
        for n in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',s):
            q=(m/n).resolve()
            if not q.suffix:q=next(q.with_suffix(e) for e in ('.pdf','.png','.jpg') if q.with_suffix(e).exists())
            if not q.is_file():raise FileNotFoundError(q)
            seen.add(q)
    seen.update((m/'sn-jnl.cls',m/'sn-basic.bst'))
    return sorted(seen)
def archive(root,path):
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(root.parent))
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ArithmeticError('Archive failed CRC verification')
        return len(z.infolist())
def main():
    if STAGE.exists() or SOURCE.exists():raise ValueError('Refuse to overwrite a completed delivery stage')
    audits=['count_relaxation_audit.json','empirical_clarification_audit.json','literature_positioning_audit.json','editorial_clarification_audit.json','final_pdf_audit.json']
    for n in audits:
        if not (ROOT/'minor_revision'/n).is_file():raise ValueError('Missing completed audit: '+n)
    old=json.loads((BASE/'PACKAGE_INPUT_HASHES.json').read_text())
    changed=[];unchanged=[]
    for n,h in old.items():
        p=ROOT/n
        if not p.is_file():raise FileNotFoundError(n)
        if digest(p)==h:unchanged.append(n)
        else:changed.append(n)
    permitted=lambda n:n.startswith('manuscript/') or n.startswith('novelty/build_logs/') or n=='novelty/cross_reference_check.json'
    unexpected=[n for n in changed if not permitted(n)]
    if unexpected:raise ArithmeticError('Unexpected input changes: '+repr(unexpected))
    protected_prefixes=('certified/','joint_ppssl/','data/','inputs/','saved_diagnostics/','support/','published_tables/','novelty/calibration_stopping/','novelty/theory/')
    protected=[n for n in old if n.startswith(protected_prefixes) or n in ('requirements.txt','reproduce_tables.py','reproduce_novelty.py','manuscript/novelty_constructive_policy.tex','manuscript/supplement_sections/novelty_constructive_policy_proof.tex')]
    if any(n not in unchanged for n in protected):raise ArithmeticError('Frozen science input changed')
    freeze=json.loads((ROOT/'novelty/calibration_stopping/protocol_frozen.json').read_text())
    for n,h in freeze['source_hashes'].items():
        if digest(ROOT/n)!=h:raise ArithmeticError('Calibration freeze changed: '+n)
    pages={n:len(fitz.open(ROOT/'manuscript'/f'{n}.pdf')) for n in ('manuscript','supplement')}
    for n in pages:
        lines=(ROOT/'manuscript'/f'{n}.log').read_text().splitlines()
        bad=[s for s in lines if re.search(r'Overfull|undefined|multiply defined|Missing character',s,re.I)]
        if bad:raise ArithmeticError(bad)
    frozen_audit={'passed':True,'baseline_manifest_sha256':digest(BASE/'PACKAGE_INPUT_HASHES.json'),'baseline_manifest_files':len(old),'unchanged_files':len(unchanged),'changed_document_or_build_files':changed,'protected_scientific_files':len(protected),'protected_files_unchanged':True,'calibration_frozen_source_files':len(freeze['source_hashes']),'calibration_source_hashes_match':True,'new_experiments':0,'models_refitted':0,'policies_retuned':0,'old_replay_receipts_preserved':True,'scope':'Hash verification of all delivered baseline inputs. This minor revision changes formal specification and reporting, not the completed mathematical or empirical outputs.','unchanged_paths':unchanged,'protected_paths':protected}
    write(ROOT/'minor_revision/frozen_science_audit.json',frozen_audit)
    shutil.copytree(ROOT,STAGE,ignore=shutil.ignore_patterns('__pycache__','pdf_review'))
    # Keep completed build evidence outside the editable document directory.
    shutil.copytree(ROOT/'novelty/build_logs',STAGE/'novelty/build_logs',dirs_exist_ok=True)
    for n in ('manuscript','supplement'):
        shutil.copy2(ROOT/'manuscript'/f'{n}.log',STAGE/'minor_revision'/f'{n}_final_build.log')
    history=STAGE/'historical/novelty_revision_20261208';history.mkdir(parents=True)
    for n in ('README.md','REVISION_REPORT.md','COMPLETION_STATUS.json','PACKAGE_INPUT_HASHES.json'):
        shutil.copy2(BASE/n,history/n)
    for n in changed:
        p=history/'changed_inputs'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BASE/n,p)
    readme=(BASE/'README.md').read_text()
    readme=readme.replace('# Finite-pool evidence acquisition: completed novelty revision','# Finite-pool evidence acquisition: completed minor revision')
    readme=readme.replace('revised on 8 December 2026 for Knowledge and Information Systems.', 'minor revision completed on 8 December 2026 for Knowledge and Information Systems.')
    readme=re.sub(r'The final article is \d+ pages and the technical supplement is \d+ pages\.',f"The final article is {pages['manuscript']} pages and the technical supplement is {pages['supplement']} pages.",readme)
    intro='''\n## Changes in this minor revision\n\nThe main article now states the complete pairwise count-relaxation program for the masked model and the exact implemented stopping tests. The related-work paragraph distinguishes the priced/capped frontier from classical composite testing. The supplement specifies the paired maximum-standardized bootstrap, its two separate cost families and the sparse-cell rule. The discussion reports both strict-radius cohort frequencies. Headline computational savings are identified as mean per-request process CPU. `REVISION_REPORT.md` answers every requested change.\n\nAll frozen experimental sources, data and numerical results are unchanged. `minor_revision/frozen_science_audit.json` verifies those files against the prior delivered package, and the prior replay receipts remain intact. No experiment, policy tuning or model fitting was repeated for this editorial/formal revision. The existing replay command below continues to reproduce the unchanged analyses.\n'''
    readme=readme.replace('\n## Reproduce the new analyses\n',intro+'\n## Reproduce the new analyses\n')
    start=readme.index('`PACKAGE_INPUT_HASHES.json` authenticates')
    end=readme.index('\n\nThe new paid-record audit',start)
    readme=readme[:start]+'''`PACKAGE_INPUT_HASHES.json` authenticates this delivery except itself. `minor_revision/frozen_science_audit.json` checks every input against the preceding novelty-revision package and identifies the manuscript/build changes. All protected scientific files match exactly. The preceding manifest, README, report, completion status and old bytes of changed inputs are preserved under `historical/novelty_revision_20261208/`. Older study provenance and its original manifest remain under `historical/`. Historical absolute paths identify origin and are not runtime dependencies.\n'''+readme[end:]
    write(STAGE/'README.md',readme)
    shutil.copy2(ROOT/'minor_revision/RESPONSE_TO_MINOR_REVIEW.md',STAGE/'REVISION_REPORT.md')
    status=json.loads((BASE/'COMPLETION_STATUS.json').read_text());status.update({'status':'minor_revision_completed_and_verified','revision':'formal_and_reporting_clarifications','document_pages':pages,'new_experiments_in_minor_revision':0,'policies_retuned_in_minor_revision':0,'protected_scientific_files_unchanged':len(protected),'checked_utc':datetime.now(timezone.utc).isoformat(),'validation_in_this_revision':'Formal text checked against existing proof and frozen implementation; protected file hashes verified; PDFs rebuilt and visually inspected. Prior numerical replay receipts preserved.'})
    write(STAGE/'COMPLETION_STATUS.json',status)
    files=closure();source_hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    write(STAGE/'verification/minor_source_closure.json',source_hashes)
    SOURCE.mkdir()
    for p in files:
        q=SOURCE/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    (SOURCE/'novelty').mkdir();shutil.copy2(ROOT/'novelty/build_documents.py',SOURCE/'novelty/build_documents.py')
    write(SOURCE/'README.md',f'''# Editable source: minor revision\n\n**{TITLE}**. Main article: {pages['manuscript']} pages. Supplement: {pages['supplement']} pages.\n\nThe archive contains the active LaTeX sources, referenced figures, bibliography files and local class/style. From this directory run:\n\n```bash\npython novelty/build_documents.py\n```\n\nUse Tectonic or a working latexmk/pdfLaTeX installation. Four builds resolve cross-document references. Standard TeX packages may need downloading on first use. The final PDFs appear in `manuscript/`. Scientific code, frozen inputs and results are supplied in `KAIS_Minor_Revision_Research_Package_20261208.zip`.\n''')
    write(SOURCE/'SOURCE_HASHES.json',{str(p.relative_to(SOURCE)):digest(p) for p in sorted(SOURCE.rglob('*')) if p.is_file()})
    for n in protected:
        if digest(STAGE/n)!=old[n]:raise ArithmeticError('Staged science differs: '+n)
    manifest={str(p.relative_to(STAGE)):digest(p) for p in sorted(STAGE.rglob('*')) if p.is_file() and p!=STAGE/'PACKAGE_INPUT_HASHES.json' and '__pycache__' not in p.parts}
    write(STAGE/'PACKAGE_INPUT_HASHES.json',manifest)
    for n,h in manifest.items():
        if digest(STAGE/n)!=h:raise ArithmeticError('Final package changed: '+n)
    outputs=[]
    for src,n in ((ROOT/'manuscript/manuscript.pdf','Khan_Finite_Pool_Evidence_Minor_Revision_20261208.pdf'),(ROOT/'manuscript/supplement.pdf','Khan_Finite_Pool_Evidence_Minor_Revision_Supplement_20261208.pdf'),(ROOT/'minor_revision/RESPONSE_TO_MINOR_REVIEW.md','Response_to_Minor_Review_20261208.md')):
        dest=DELIVERY/n;shutil.copy2(src,dest);outputs.append(dest)
    sizes={}
    for tree,n in ((SOURCE,'Khan_Finite_Pool_Evidence_Minor_Revision_Source_20261208.zip'),(STAGE,'KAIS_Minor_Revision_Research_Package_20261208.zip')):
        dest=DELIVERY/n;sizes[n]=archive(tree,dest);outputs.append(dest)
    index={'title':TITLE,'revision':'minor','date':'2026-12-08','document_pages':pages,'frozen_scientific_files_unchanged':len(protected),'new_experiments':0,'package_files':len(manifest)+1,'artifacts':[{'filename':p.name,'bytes':p.stat().st_size,'sha256':digest(p),'archive_members':sizes.get(p.name)} for p in outputs]}
    write(DELIVERY/'Finite_Pool_Minor_Revision_File_Index_20261208.json',index)
    print(json.dumps(index,indent=2))
if __name__=='__main__':main()
