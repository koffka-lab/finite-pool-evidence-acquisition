"""Row-held-out full-matrix requests with recorded labels and simulated tariffs."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import csv
from dataclasses import replace
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time
import types

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'novelty/calibration_stopping'))
sys.path.insert(0, str(HERE.parent / 'matrix'))
from fixed_budget import core, execute_adaptive, execute_fixed
from stochastic_evidence import ToolBatch, build_shared_permutation_menu, readonly

DESIGN = json.loads((HERE / 'design.json').read_text())
RATES = (.10, .20, .10, .05)
C = np.eye(10)
P = np.array([.5, .5])
N = 1280
GOLD = 40
EPS = DESIGN['radius']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def split():
    idx = np.random.default_rng(19072026).permutation(1797)
    return idx[:317], idx[317:517], idx[517:1157], idx[1157:]


def neighbors(train_x, train_y, query):
    """All columns are from the historical bank, including ties."""
    outputs = []
    for n in [128, 64, 128, 317]:
        dist = cdist(query, train_x[:n], metric='sqeuclidean')
        outputs.append(train_y[np.argsort(dist, kind='stable')[:, :3]])
    return np.stack(outputs)


def corpus():
    X, Y = load_digits(return_X_y=True)
    X = X / 128.
    tr, pilot, *pools = split()
    assert X.shape == (1797, 64) and len(np.unique(np.r_[tr, pilot, *pools])) == len(Y)
    fitted = neighbors(X[tr], Y[tr], X[pilot])
    pilot_mismatch = (fitted != Y[pilot, None]).mean((1, 2))
    pilot_mismatch[0] = (fitted[0] // 2 != Y[pilot, None] // 2).mean()
    xs = tuple(X[t] for t in pools)
    ys = tuple(Y[t] for t in pools)
    private_predictions = tuple(neighbors(X[tr], Y[tr], x) for x in xs)
    info = dict(input_hash=core.array_hash(X, Y), split_hash=core.array_hash(*split()),
                train_size=len(tr), pilot_size=len(pilot), test_size=sum(map(len, xs)),
                pilot_mismatch=pilot_mismatch.tolist(),
                predictions_hash=core.array_hash(*private_predictions))
    return xs, ys, private_predictions, info


def menu(price):
    base = build_shared_permutation_menu(n_clients=2, K=10, groups=5, uniform_noise=RATES)
    prices = readonly(np.tile(np.asarray(DESIGN['prices'][price], float), (2, 1)))
    manifest = dict(base.manifest, prices=prices.tolist(),
                    potential_key='digits.py, indexed by draw, client, source, repeat and row',
                    conditional_fresh_tool_noise='working assumption, see design.json for stress arms')
    return replace(base, prices=prices, manifest=manifest, sha256=sha(encoded(manifest)))


def bits(seed):
    return np.random.default_rng([seed, 912]).integers(2, size=2)


def config(cap):
    return dict(gold_delta_per_epoch=.025, moment_delta_per_epoch=.02,
                channel_delta=.01, whole_run_delta=.05,
                cumulative_cap_fractions=[cap, cap], audit_cap_per_client_epoch=64,
                audit_share=.20, fixed_budgets={'0.10': DESIGN['fixed_audits']})


def shocks(seed, mode, i, a, r, ids):
    """Potential outcomes coupled across policies. Columns are independent uniforms."""
    if mode == 'batch':
        u = np.random.default_rng([seed, 913, r]).random((1, 3))
        return np.repeat(u, len(ids), axis=0)
    if mode == 'case':
        a = r = 0
    # Fresh draws are independent of production selection and of anchor sampling.
    return np.random.default_rng([seed, 914, i, a, r]).random((N // 2, 3))[ids]


class Provider(core.PaidEvidenceStore):
    """Retain upstream accounting, gold, audit and commit methods.

    Each invocation is paid and has a new call ID. In dependence scenarios the
    LR rule *assumes* conditional freshness despite shared random shocks.
    """
    def __init__(self, deck, xs, ys, fitted, mode, seed):
        super().__init__(deck, xs, ys, bits(seed), seed=seed)
        self._mode = mode
        self._fitted = fitted

    def _generate(self, i, a, ids, r):
        u, v, w = shocks(self.seed, self._mode, i, a, r, ids).T
        if self._mode == 'learned':
            y = self._fitted[i][a, ids, (3*w).astype(int)]
            rate = .01
        else:
            y = self._labels[i][ids]
            rate = RATES[a]
        n = 10 if a else 5
        nominal = y if a else y // 2
        out = np.where(u < rate, (n*v).astype(int), nominal)
        if self._mode in ('shift10', 'shift35'):
            out = np.where(w < int(self._mode[-2:])/100., 0, out)
        return out ^ self._hypotheses[i] if a else out

    def tools(self, client, ids, source, *, phase='production'):
        c0, w0 = time.process_time(), time.perf_counter()
        i, ids = self._ids(client, ids)
        a = int(source)
        if not 0 <= a < 4:
            raise ValueError('Unknown source')
        repeats = self._repeat[i][a][ids].copy()
        out = np.empty(len(ids), int)
        for r in np.unique(repeats):
            mask = repeats == r
            out[mask] = self._generate(i, a, ids[mask], int(r))
        self._repeat[i][a][ids] += 1
        calls = tuple(range(self._next_call, self._next_call + len(ids)))
        self._next_call += len(ids)
        for j, response, r, call in zip(ids, out, repeats, calls):
            self._cache[call] = dict(client=i, case=int(j), source=a, outcome=int(response),
                                     epoch=0, call_id=call, repeat=int(r))
        price = float(len(ids)*self.menu.prices[i, a])
        self._record(dict(operation='tool', phase=phase, client=i, source=a, ids=ids.tolist(),
                          outcomes=out.tolist(), call_ids=list(calls), repeats=repeats.tolist(),
                          fresh_count=len(ids), epoch=0, price=price,
                          cached_outputs_counted_as_fresh=False), c0, w0)
        return ToolBatch(readonly(out), calls, price)


def request(solver, arm, store, cache, cap, seed, fast=False):
    cfg = config(cap)
    args = store, P, C, cache
    if solver == 'native':
        if arm == 'gold':
            return core.execute_policy(*args, 'gold', EPS, cfg, seed, None)
        if fast:
            # Same executor, with the vectorized planning calculations used for
            # the centered comparison. The controller still uses the native bound.
            import matrix
            execute = core.execute_policy
            faster = types.FunctionType(execute.__code__,
                {**execute.__globals__, 'plan_channel_policy': matrix.planner(arm)},
                name='execute_memoized', argdefs=execute.__defaults__, closure=execute.__closure__)
            return faster(*args, 'shared', EPS, cfg, seed, None)
        if arm == 'fixed':
            return execute_fixed(*args, EPS, cfg, seed, DESIGN['fixed_audits'])
        return execute_adaptive(*args, EPS, cfg, seed)
    import tight
    import matrix
    if arm == 'gold':
        return tight.execute(*args, EPS, cfg, seed, delta=cfg['gold_delta_per_epoch'])
    plan = matrix.planner(arm, tight.best_local_plan)
    return tight.execute(*args, EPS, cfg, seed, plan)


def prices_and_counts(record, cap):
    ledger = record['ledger']
    total = sum(l['price'] for l in ledger)
    audits = [l for l in ledger if l.get('phase') == 'audit']
    audit = sum(l['price'] for l in audits)
    for i in range(2):
        assert sum(e['price'] for e in audits if e['client'] == i) <= .20*cap*N/2*GOLD
    assert total == record['total_cost'] <= cap*N*GOLD
    assert audit + record['success']*record['production_planned_cost'] == total
    return total, audit


def summarize(record, target, key, cap, seed):
    total, audit = prices_and_counts(record, cap)
    ok = record['success']
    plans = record['local_plans']
    wrong = sum(int(r['source'] >= 0 and r['nominal'] != b) for r, b in zip(plans, bits(seed)))
    error = float(np.linalg.norm(np.asarray(record['moment']) - target)) if ok else None
    if ok:
        assert record['radius'] <= EPS + 1e-10
    return dict(**key, returned=int(ok), tariff=total, audit=audit,
                production=total-audit, audits=len(record['audits']),
                gold=record['gold_count_total'], tools=record['tool_count_total'],
                certificate=record.get('certificate', 'native'),
                s0=plans[0]['source'], s1=plans[1]['source'],
                n0=plans[0]['n'], n1=plans[1]['n'],
                wrong_bits=wrong if ok else '', radius=record['radius'] if ok else '',
                error=error if ok else '', miss=int(ok and error > EPS),
                violation=int(ok and error > record['radius']),
                payload=record['logical_payload_bytes'])


def keep(record, row):
    """Every paid observation plus frozen plans, sufficient for independent reconstruction."""
    for event in record['ledger']:
        for k in ['cpu_seconds', 'wall_seconds', 'serialized_bytes']:
            event.pop(k, None)
    return encoded(dict(row=row, plans=record['local_plans'], ledger=record['ledger'],
                        supports=record['supports'], moment_hash=core.array_hash(
                            np.asarray(record['moment'])) if record['success'] else None))


def run(out, solver, fast=False):
    out.mkdir(parents=True, exist_ok=False)
    start = time.process_time()
    xs, ys, fitted, info = corpus()
    decks = {k: menu(k) for k in ('base', 'reversal', 'surge')}
    caches = {k: core.CorrectionCache(deck, C) for k, deck in decks.items()}
    # Evaluation only. This array never enters a policy call.
    target = sum(C[:, y] @ x / N for y, x in zip(ys, xs))
    rows = []
    with (out / 'events.jsonl.gz').open('xb') as raw, gzip.GzipFile(
            filename='', fileobj=raw, mode='wb', compresslevel=5, mtime=0) as stream:
        for d in range(DESIGN['seeds']):
            seed = DESIGN['seed_first'] + d
            for mode, price, cap in DESIGN['scenarios']:
                for arm in DESIGN['native']:
                    store = Provider(decks[price], xs, ys, fitted, mode, seed)
                    key = dict(seed=seed, solver=solver, mode=mode, price=price, cap=cap, arm=arm)
                    result = request(solver, arm, store, caches[price], cap, seed, fast)
                    row = summarize(result, target, key, cap, seed)
                    rows.append(row)
                    stream.write(keep(result, row) + b'\n')
            if (d+1) % 8 == 0:
                print(solver, d+1, 'draws, CPU seconds', round(time.process_time()-start, 3), flush=True)
    write(out / 'requests.csv', rows)
    info.update(rows=len(rows), target_sha256=core.array_hash(target),
                design_sha256=sha((HERE / 'design.json').read_bytes()),
                python=platform.python_version(), packages={k: version(k) for k in
                    ('numpy', 'scipy', 'scikit-learn', 'threadpoolctl')})
    (out / 'run.json').write_bytes(encoded(info)+b'\n')


def write(path, rows):
    with path.open('x', newline='') as fout:
        writer = csv.DictWriter(fout, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('solver', choices=['native', 'centered'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--fast-native', action='store_true')
    args = parser.parse_args()
    run(args.output, args.solver, args.fast_native)
