"""New paired draws on the fixed OpenRCA2 incident corpus. CPU only."""
import argparse
import csv
import gzip
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from audit import REC, N, C, acquire_oracle

sys.path.insert(0, str(REC.parent / 'venues' / 'icdm'))
import corpus
import study
from estimation import validated_multi
from pools import pools, digest

START, DRAWS = 881220001, 64
METHODS = dict(uniform=study.uniform, calibrated=study.calibrated,
               multippi=study.multippi, multippi_dual=validated_multi.multippi,
               amppi=study.amppi, ppat=study.ppat, ppat_lean=study.ppat,
               wang_crossppi=corpus.wang, finite_crossppi=corpus.wang)
CAPS = study.FRACTIONS


def draw(seed):
    rng = np.random.default_rng(seed)
    return rng.choice(N, study.PILOT, replace=False), int(rng.integers(2**31))


def finite(raw, info, n):
    """Use the known subtotal on paid cases and correct the complement only."""
    if not 0 < n < N:
        raise ValueError('Expected a nonempty verified set and complement')
    estimate = (n*info['gold_mean'] + (N-n)*(info['unverified_mean']+info['residual']))/N
    if abs(estimate - (raw - n/N*info['score_shift'])) > 1e-12:
        raise AssertionError('Finite-population identity')
    return float(estimate)


def fit(name, X, D, cap, seed):
    """Only the evaluator handles D. Each policy has a new ledger."""
    pilot, rs = draw(seed)
    budget = int(N*C[0]*cap)
    buy, seen, trace = acquire_oracle(D, budget)
    costs = C[:2] if name == 'ppat_lean' else C
    est, info = METHODS[name](X, buy, costs.copy(), budget, pilot.copy(), rs)
    if name == 'finite_crossppi':
        est = finite(est, info, int(seen[:,0].sum()))
    if not np.isfinite(est) or not seen[pilot,0].all():
        raise ArithmeticError('Invalid fit')
    return dict(draw_seed=rs, budget=budget, estimate=float(est), spent=int(seen.sum(0)@C),
                counts=seen.sum(0).tolist(), paid_hash=digest(D[seen].tobytes()),
                calls=trace, details=info)


def block(job):
    key, X, D, seed = job
    X.setflags(write=False)
    out = []
    for cap in CAPS:
        for name in METHODS:
            r = fit(name,X,D,cap,seed)
            out.append(dict(task=key[0],view=key[1],bank=key[2],cap=cap,seed=seed,method=name,**r))
    return out


def init():
    global threads
    threads = threadpool_limits(limits=1)


def run(out, workers):
    data, receipt = pools()
    if receipt != json.loads((REC/'records'/'input_check.json').read_text()):
        raise ValueError('Archive mismatch')
    out.mkdir(parents=True,exist_ok=False)
    jobs = [(key,X,D,seed) for seed in range(START, START+DRAWS) for key,(X,D) in data.items()]
    with gzip.GzipFile(str(out/'ledgers.csv.gz'),'xb',compresslevel=6,mtime=0) as gz, \
            io.TextIOWrapper(gz,encoding='utf-8',newline='') as f, \
            ProcessPoolExecutor(workers,initializer=init) as pool:
        for i,rows in enumerate(pool.map(block,jobs)):
            if not i:
                writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
                writer.writeheader()
            for r in rows:
                for field in ['counts','calls','details']:
                    r[field]=study.encode(r[field]).decode()
                writer.writerow(r)
            if (i+1) % len(data) == 0:
                print((i+1)//len(data),'/',DRAWS,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    run(a.out,a.workers)
