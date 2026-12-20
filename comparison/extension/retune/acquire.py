"""Fresh two-stage CPU study with the pre-specified centered matrix planner."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'matrix'))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from run import (core, fast, tight, planner, Scores, summarize, check,
                 csv_bytes, np, threadpool_limits)

D = json.loads((HERE/'design.json').read_text())
PARENT = HERE/D['parent_protocol']
EPS, CAP = D['radius'], D['cap']


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def validate_design():
    for line in (HERE/'design.sha256').read_text().splitlines():
        digest, name = line.split('  ')
        check(fingerprint((HERE/name).read_bytes()) == digest, 'Design or upstream dependency changed: ' + name)
    check(fingerprint(PARENT.read_bytes()) == D['parent_protocol_sha256'], 'Protocol changed')
    prior = json.loads(PARENT.read_text())
    seeds = D['development'] + D['test']
    check(len(set(seeds)) == len(seeds) == 80 and
          not set(seeds).intersection(prior['confirmation_seeds']+prior['development_seeds']),
          'Overlapping worlds')


def world(job):
    stage, seed, selected, direct = job
    threadpool_limits(limits=D['threads_per_worker'])
    cpu, wall = time.process_time(), time.perf_counter()
    cfg = json.loads(PARENT.read_text())
    cfg['cumulative_cap_fractions'][0] = CAP
    X, p, menu, labels, truths, meta = core.make_world(seed, cfg)
    responses, geometry, rows = {}, {}, []
    for task, C in [('coarse', menu.coarse), ('fine', np.eye(menu.K))]:
        target = sum(p[i]/len(x)*C[:, labels[i]] @ x for i, x in enumerate(X))
        cache = core.CorrectionCache(menu, C)
        scores = Scores(menu, C)
        if stage == 'development':
            cases = [('candidate', k) for k in D['candidate_limits']]
        else:
            cases = [('adaptive', None), ('selected', selected[task]), ('fixed64', 64)]
        for rule, limit in cases:
            arm = 'adaptive' if limit is None else 'fixed'
            cfg['fixed_budgets'][f'{EPS:.2f}'] = 64 if limit is None else limit
            s = seed + round(EPS*10000) + (100000 if task == 'fine' else 0)
            if direct:
                store = core.PaidEvidenceStore(menu, X, labels, truths[0], seed=seed)
            else:
                store = fast.Store(menu, X, labels, truths[0], seed=seed, responses=responses)
            store._tight_geometry = geometry
            plan = planner(arm, tight.best_local_plan, scores, gold_option=True,
                           calibration=core.FiniteCalibration if direct else fast.Calibration)
            result = tight.execute(store, p, C, cache, EPS, cfg, s, plan)
            item = summarize(store, result, target, arm, seed, task, EPS, CAP, cfg, truths[0],
                             meta['gold_census_tariff'])
            rows.append(dict(stage=stage, rule=rule, limit=limit, **item))
    return rows, dict(stage=stage, seed=seed, requests=len(rows),
                      process_seconds=round(time.process_time()-cpu, 6),
                      elapsed_seconds=round(time.perf_counter()-wall, 6))


def fit(rows):
    """Service first, then all-request percentage cost, then smaller limit."""
    chosen = {}
    for task in D['tasks']:
        def score(limit):
            sub = [r for r in rows if r['task']==task and int(r['limit'])==limit]
            check(sorted(int(x['seed']) for x in sub)==D['development'], 'Invalid development sample')
            return (-sum(int(x['success']) for x in sub),
                    sum(float(x['tariff_pct']) for x in sub)/len(sub), limit)
        chosen[task] = min(D['candidate_limits'], key=score)
    return chosen


def write_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write('\n')


def execute(out, workers, direct):
    validate_design()
    out.mkdir(parents=True, exist_ok=False)
    total_start = time.perf_counter()
    metadata = dict(python=platform.python_version(), workers=workers, blas_threads=1,
                    processor=next((s.split(':',1)[1].strip() for s in
                              Path('/proc/cpuinfo').read_text().splitlines()
                              if s.startswith('model name')), 'unknown') if Path('/proc/cpuinfo').exists() else platform.machine(),
                    packages={n:version(n) for n in ['numpy','scipy','threadpoolctl']},
                    direct=direct, design_sha256=fingerprint((HERE/'design.json').read_bytes()))
    print(json.dumps(metadata), flush=True)
    timings, selected = [], None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stage in ('development','test'):
            rows = []
            start = time.perf_counter()
            jobs = [(stage, seed, selected, direct) for seed in D[stage]]
            for k, (block, timing) in enumerate(pool.map(world, jobs),1):
                rows.extend(block)
                timings.append(timing)
                if k==1 or k%8==0:
                    print(stage, k, 'of', len(jobs), timing, flush=True)
            raw = csv_bytes(rows)
            with (out/(stage+'.csv.gz')).open('xb') as f:
                f.write(gzip.compress(raw, compresslevel=6, mtime=0))
            metadata[stage] = dict(requests=len(rows), csv_sha256=fingerprint(raw),
                wall_seconds=round(time.perf_counter()-start,6),
                sum_worker_cpu_seconds=round(sum(t['process_seconds'] for t in timings
                                                  if t['stage']==stage),6))
            if stage=='development':
                selected = fit(rows)
                write_json(out/'selection.json', dict(limits=selected,
                    design_sha256=metadata['design_sha256'], development_sha256=fingerprint(raw)))
                print('FROZEN before test generation', selected, flush=True)
            print(stage, metadata[stage], flush=True)
    metadata['total_wall_seconds'] = round(time.perf_counter()-total_start,6)
    (out/'timings.csv').write_bytes(csv_bytes(timings))
    write_json(out/'cpu.json',metadata)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,choices=[1,2,3],default=D['workers'])
    parser.add_argument('--direct',action='store_true',help='Disable indexed audit and likelihood caches')
    a=parser.parse_args()
    execute(a.output,a.workers,a.direct)
