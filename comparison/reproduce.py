"""Rebuild results in a separate directory. The source checkout stays untouched."""
from pathlib import Path
from shutil import copy2
import argparse, sys, subprocess, os, csv, math, json, tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ENV={**os.environ, **{name:'1' for name in
    ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')}}

def run(directory, *args, stdout=None):
    print(f'[{directory.name}]',*args,flush=True)
    subprocess.run([sys.executable,'-B',*map(str,args)],cwd=directory,
                   env=ENV,check=True,stdout=stdout)

def tables(root):
    d=root/'comparison'
    with tempfile.TemporaryDirectory() as name:
        out=Path(name)
        run(d/'recorded','tables.py','results',out)
        for file in ('recorded_table.tex','audit_tables.tex'):
            if (out/file).read_bytes()!=(d/'paper'/file).read_bytes():
                raise ValueError(file)
        for folder, command in [('projection',['render.py']),('certified_run',['table.py','results'])]:
            target=out/(folder+'.tex')
            with target.open('w') as stream:
                run(d/folder,*command,stdout=stream)
            if target.read_text().strip() not in (d/folder/'study.tex').read_text():
                raise ValueError(folder)
    print('Reconstructed article and supplement tables match the TeX sources.')

def exact(original, replayed):
    if original.is_dir():
        files = {p.relative_to(original) for p in original.rglob('*') if p.is_file()}
        generated = {p.relative_to(replayed) for p in replayed.rglob('*') if p.is_file()}
        if not files or files != generated:
            raise ValueError(f'{original.name} file list differs: {files ^ generated}')
        for name in sorted(files):
            exact(original/name, replayed/name)
    elif original.read_bytes() != replayed.read_bytes():
        raise ValueError(f'Replay differs from {original.relative_to(HERE)}')

def replay_ledgers():
    # These operations have separate outputs. Limit parallel work on small CPU hosts.
    from concurrent.futures import ThreadPoolExecutor
    jobs = [
        ('certified_run', 'analyse.py', 'records', 'results'),
        ('certified_run', 'verify.py', 'records', 'verification.json'),
        ('projection', 'audit.py', '--output', 'response_audit.json'),
        ('projection', 'analyze.py', '--output', 'analysis'),
        ('projection', 'sensitivity.py', '--output', 'sensitivity'),
        ('projection', 'solver_check.py', '--output', 'solver_analysis'),
        ('recorded', 'analyse.py', '--output', 'results'),
        ('venues', 'export_metrics.py', None, 'outcomes.csv'),
    ]
    with tempfile.TemporaryDirectory() as name:
        def replay(job):
            folder, script, option, result = job
            src = HERE/folder
            dst = Path(name)/folder/result
            dst.parent.mkdir(exist_ok=True, parents=True)
            run(src, script, *([option] if option else []), dst)
            exact(src/result, dst)
            print('Matched', folder, result, flush=True)
        with ThreadPoolExecutor(max_workers=min(3, os.cpu_count() or 1)) as pool:
            list(pool.map(replay, jobs))
        run(HERE/'recorded', 'replay.py')
        out = Path(name)/'refinement'
        run(HERE/'refinement', 'verify.py', '--output', out)
        exact(HERE/'refinement/results/checks.csv', out/'checks.csv')
    for folder in ('estimation', 'labeling', 'recorded', 'certified_run',
                   'projection', 'venues/tkde', 'venues/tkdd', 'venues/icdm'):
        run(HERE/folder, '-m', 'unittest', 'discover', '-v')
    print('Saved-event replay and all study tests passed.')

def setup(out):
    out.mkdir(parents=True,exist_ok=False)
    # Stage only the code, design locks and public inputs needed for computation.
    source=['comparison/**/*.py','comparison/**/*protocol.json','certified/**/*.py',
            'novelty/calibration_stopping/fixed_budget.py','inputs/Original_OpenRCA2_Table_Inputs.zip',
            'PACKAGE_INPUT_HASHES.json','novelty/theory/frozen_verification_protocol.json',
            'novelty/theory/results/*.csv']
    for pat in source:
        for p in ROOT.glob(pat):
            if '_work' in p.parts or '__pycache__' in p.parts:
                continue
            q=out/p.relative_to(ROOT)
            q.parent.mkdir(parents=True,exist_ok=True)
            copy2(p,q)

def match(directory,file,omit=()):
    src=HERE/directory/file
    dst=target/'comparison'/directory/file
    with src.open(newline='') as a, dst.open(newline='') as b:
        for i,(x,y) in enumerate(zip(csv.DictReader(a),csv.DictReader(b),strict=True)):
            if x.keys()!=y.keys():
                raise ValueError(f'{file} columns')
            for k,u in x.items():
                if k in omit or u==y[k]:
                    continue
                if not math.isclose(float(u),float(y[k]),abs_tol=1e-8,rel_tol=1e-8):
                    raise ValueError(f'{file} row {i} column {k}: {u} versus {y[k]}')
    print('Matched',directory,file)

def matrix():
    c=target/'comparison/certified_run'
    run(c,'experiment.py','run','--workers','4','--output','work')
    run(c,'archive.py','work','records')
    run(c,'analyse.py','records','results')
    run(c,'verify.py','records','verification.json')
    match('certified_run','results/requests.csv',('cpu','wall'))
    actual=json.loads((c/'results/audit.json').read_text())['science_sha256']
    if actual!=json.loads((HERE/'certified_run/results/audit.json').read_text())['science_sha256']:
        raise ValueError('Matrix scientific digest')
    d=target/'comparison/projection'
    for cmd,dest in [('run.py','records'),('ppat_pilot.py','pilot_records'),('solver_run.py','solver_records')]:
        run(d,cmd,'run','--output',dest)
    for cmd,dest in [('analyze.py','analysis'),('sensitivity.py','sensitivity'),('solver_check.py','solver_analysis'),('audit.py','response_audit.json')]:
        run(d,cmd,'--output',dest)
    match('projection','analysis/summary.csv',('cpu','wall'))
    match('projection','solver_analysis/solver_summary.csv')
    match('projection','sensitivity/pilot_summary.csv',('cpu','wall'))

def incidents():
    d=target/'comparison/recorded'
    run(d,'study.py','run','--output','records','--workers','3')
    run(d,'verification.py','run','--input','records','--output','validation')
    run(d,'dual.py','dual_results')
    run(d,'analyse.py','--output','results')
    run(d,'replay.py')
    for filename in ('primary','certificate','contrasts','selection'):
        match('recorded','results/'+filename+'.csv',('cpu',))
    v=target/'comparison/venues'
    run(v/'icdm','corpus.py','results')
    run(v/'icdm','corpus.py','--unpenalized','unpenalized')
    run(v/'tkde','run.py','records')
    for stage in ('run','analyze'):
        run(v/'tkdd','run.py',stage,'--output','results')
    run(v,'export_metrics.py','outcomes.csv')
    match('venues','outcomes.csv')
    for folder in ('icdm/results','icdm/unpenalized','tkde/records','tkdd/results'):
        match('venues',folder+'/summary.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--replay-ledgers', action='store_true', help='Reconstruct saved analyses, audit events and run study tests')
    modes.add_argument('--fresh',type=Path,help='New output directory for a full CPU run')
    p.add_argument('--only',choices=['matrix','incidents','all'],default='all')
    args=p.parse_args()
    if not args.fresh and args.only != 'all':
        p.error('--only requires --fresh')
    run(HERE,'check.py')
    tables(ROOT)
    if args.replay_ledgers:
        replay_ledgers()
    if args.fresh:
        target=args.fresh.resolve()
        setup(target)
        if args.only in ('matrix','all'):
            matrix()
        if args.only in ('incidents','all'):
            incidents()
