"""Stage a portable research package without changing historical scientific inputs."""
from pathlib import Path
import re,shutil,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/dev/shm/KAIS_Major_Revision_Research_Package_20261208')
STAGE=Path('/dev/shm/KAIS_Novelty_Revision_Research_Package_20261208')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_closure():
    m=ROOT/'manuscript';todo=[m/'manuscript.tex',m/'supplement.tex'];files=set()
    while todo:
        p=todo.pop().resolve()
        if p in files:continue
        if not p.is_file():raise FileNotFoundError(p)
        files.add(p);s=p.read_text()
        for name in re.findall(r'\\(?:input|include)\{([^}]+)\}',s):
            q=m/name
            if not q.suffix:q=q.with_suffix('.tex')
            todo.append(q)
        for group in re.findall(r'\\bibliography\{([^}]+)\}',s):
            for name in group.split(','):files.add((m/(name+'.bib')).resolve())
        for name in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',s):
            q=m/name
            if not q.suffix:
                q=next((q.with_suffix(ext) for ext in ('.pdf','.png','.jpg') if q.with_suffix(ext).exists()),q)
            if not q.is_file():raise FileNotFoundError(q)
            files.add(q.resolve())
    files.update({m/'sn-jnl.cls',m/'sn-basic.bst'})
    return sorted(files)
def main():
    if STAGE.exists():raise ValueError('Refuse to overwrite an existing package stage')
    shutil.copytree(BASE,STAGE,ignore=shutil.ignore_patterns('__pycache__'))
    historical=STAGE/'historical';historical.mkdir()
    for name in ('README.md','REVISION_REPORT.md','COMPLETION_STATUS.json','PACKAGE_INPUT_HASHES.json'):
        if (STAGE/name).exists():shutil.copy2(STAGE/name,historical/name)
    shutil.copytree(ROOT/'novelty',STAGE/'novelty',ignore=shutil.ignore_patterns('__pycache__','pdf_review','saved_replay_check','build_main_initial.log','build_main_initial_tectonic.log'))
    for p in source_closure():
        dest=STAGE/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    for name in ('manuscript.pdf','supplement.pdf'):
        shutil.copy2(ROOT/'manuscript'/name,STAGE/'manuscript'/name)
    shutil.copy2(ROOT/'reproduce_novelty.py',STAGE/'reproduce_novelty.py')
    shutil.copy2(ROOT/'novelty/REVISION_RESPONSE.md',STAGE/'REVISION_REPORT.md')
    old=json.loads((historical/'PACKAGE_INPUT_HASHES.json').read_text())
    changed=[p for p,h in old.items() if not (STAGE/p).is_file() or digest(STAGE/p)!=h]
    if any(p!='REVISION_REPORT.md' for p in changed):raise ArithmeticError(f'Unexpected pre-existing file changes: {changed}')
    closure={str(p.relative_to(ROOT)):digest(p) for p in source_closure()}
    (STAGE/'verification/novelty_source_closure.json').write_text(json.dumps(closure,indent=2)+'\n')
    print(json.dumps({'stage':str(STAGE),'active_manuscript_dependencies':len(closure),'historical_inputs':len(old),'changed_so_far':changed}))
if __name__=='__main__':main()
