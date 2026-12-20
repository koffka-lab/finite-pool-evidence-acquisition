"""Audit paid ledgers and recompute every reported moment without running a planner."""
from digits import C, N, GOLD, EPS, HERE, DESIGN, bits, core, corpus, menu, sha
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np


def check_record(saved, xs, ys, target, deck):
    row = saved['row']
    plans = saved['plans']
    seed = row['seed']
    gold = [dict(), dict()]
    paid = calls = labels = aud = audit_cost = 0
    likelihood = np.zeros((2, 2))
    log_e = np.zeros((2, 2))
    reps = np.zeros((2, 4, 640), int)
    terminal = {}
    expected_audit = None
    for e in saved['ledger']:
        if e['operation'] == 'retain_terminal_gold':
            assert len(terminal)==2 and e['price']==0
            continue
        i = e['client']
        ids = np.asarray(e['ids'])
        assert len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<len(xs[i])
        if e['operation']=='gold':
            values = np.asarray(e['labels'])
            assert np.array_equal(values, ys[i][ids])
            new = [j for j in ids if j not in gold[i]]
            labels += len(new)
            assert new==e['new_ids'] and e['price']==GOLD*len(new)
            a = -1
        else:
            assert e['operation']=='tool'
            a = e['source']
            values = np.asarray(e['outcomes'])
            assert e['call_ids']==list(range(calls, calls+len(ids)))
            assert np.array_equal(e['repeats'], reps[i,a,ids])
            reps[i,a,ids] += 1
            calls += len(ids)
            assert e['price']==deck.prices[i,a]*len(ids)
        paid += e['price']
        if e['phase']=='audit':
            audit_cost += e['price']
            assert not terminal and len(ids)==1
            j = int(ids[0])
            if a==-1:
                assert expected_audit is None
                gold[i][j] = int(values[0])
                expected_audit = i,j
            else:
                assert expected_audit==(i,j)
                expected_audit = None
                aud += 1
                likelihood[i] += np.log([h[a][values[0], gold[i][j]] for h in deck.kernels[i]])
                mixed = np.logaddexp(*likelihood[i]) - math.log(2)
                log_e[i] = np.maximum(log_e[i], mixed-likelihood[i])
        else:
            assert e['phase']=='committed_production' and i not in terminal
            assert expected_audit is None and not set(ids).intersection(gold[i])
            assert len(ids)==plans[i]['n'] and a==plans[i]['source'] and e['price']==plans[i]['cost']
            terminal[i] = ids,values
    assert expected_audit is None
    assert (paid, calls, labels, aud, audit_cost)==tuple(row[x] for x in
        ('tariff', 'tools', 'gold', 'audits', 'audit'))
    assert paid<=row['cap']*N*GOLD
    assert len(terminal)==2*row['returned']
    delta = .025 if row['arm']=='gold' else .02
    bias = sum(t['bias'] for t in plans)
    if row['certificate']=='gold':
        radius = bias + math.sqrt(sum(t['moment_variance'] for t in plans))
        radius += math.sqrt(sum(t['tail_squared'] for t in plans))
    else:
        radius = bias + math.sqrt(sum(t['variance'] for t in plans)/delta)
    affordable = audit_cost + sum(t['cost'] for t in plans)<=row['cap']*N*GOLD
    assert row['returned']==int(affordable and radius<=EPS+1e-10)
    estimate = np.zeros_like(target)
    offset = 0.
    wrong = 0
    for i, (t,x) in enumerate(zip(plans,xs)):
        valid = np.flatnonzero(log_e[i]<np.log(400)).tolist()
        if saved['supports']:
            assert saved['supports'][i]==[valid]*4
        a = t['source']
        D = np.asarray(t['D'])
        if a>=0:
            wrong += t['nominal']!=int(bits(seed)[i])
            assert valid and t['support']==valid
            for h in valid:
                correction = D + (1/10 if t.get('centered') else 0.)
                assert np.max(abs(correction @ deck.kernels[i][h][a]-C)) < 1e-10
        if i not in terminal:
            continue
        if gold[i]:
            old = np.asarray(sorted(gold[i]))
            estimate += 1/N * C[:, [gold[i][j] for j in old]] @ x[old]
        residual = np.asarray([j for j in range(len(x)) if j not in gold[i]])
        ids,values = terminal[i]
        rng = np.random.default_rng([seed, 0, i, a+1, 640229])
        assert np.array_equal(ids, rng.choice(residual, len(ids), replace=False))
        estimate += (len(residual)/N/len(ids)) * D[:, values] @ x[ids]
        if t.get('centered'):
            offset += 1/N * (np.full((10,1), .1) @ x[residual].sum(0,keepdims=True))
    if terminal:
        estimate += offset
        assert wrong==row['wrong_bits'] and abs(radius-row['radius'])<1e-12
        assert core.array_hash(estimate)==saved['moment_hash']
        error = float(np.linalg.norm(estimate-target))
        assert abs(error-row['error'])<1e-12 and row['miss']==int(error>EPS)
        assert row['violation']==int(error>radius)
    else:
        assert row['error']=='' and row['radius']=='' and not row['miss'] and not row['violation']


def verify(root):
    xs, ys, _, meta = corpus()
    target = sum(C[:,y] @ x/N for x,y in zip(xs,ys))
    decks = {k:menu(k) for k in ('base','reversal','surge')}
    metadata = json.loads((root/'run.json').read_text())
    assert all(metadata[k]==v for k,v in meta.items())
    assert metadata['design_sha256']==sha((HERE/'design.json').read_bytes())
    assert metadata['target_sha256']==core.array_hash(target)
    with (root/'requests.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==metadata['rows']==DESIGN['seeds']*len(DESIGN['native'])*len(DESIGN['scenarios'])
    with gzip.open(root/'events.jsonl.gz') as data:
        for r,text in zip(rows,data,strict=True):
            saved = json.loads(text)
            assert {k:str(v) for k,v in saved['row'].items()}==r
            check_record(saved, xs, ys, target, decks[r['price']])
    print(root.name, 'verified', len(rows), 'requests and',
          sum(int(r['returned']) for r in rows), 'returned matrices')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', type=Path, nargs='+')
    for root in parser.parse_args().inputs:
        verify(root)
