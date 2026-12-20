"""OpenRCA2 paid incident-error classification with the CHASe acquisition rule."""
from pathlib import Path
import argparse, sys, json, gzip, csv
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'recorded'
sys.path.insert(0, str(BASE))
from pools import pools, digest
from study import (PILOT, START, DRAWS, C, FRACTIONS, acquire_oracle, encode,
                   uncertainty_verify)

ROUNDS, EPOCHS, LR, MU, TAU = 5, 10, .05, .3, .5
ARMS = ('chase', 'local_margin', 'uncertainty_verify')


def variation(history):
    return np.count_nonzero(history[1:] != history[:-1], axis=0)


def normalize(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)


def align_grad(z, contrast, difficult):
    """Equation 10, gradient wrt two pre-softmax logits for each row."""
    norm = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    h = z / norm
    d = (h * contrast).sum(axis=1, keepdims=True)
    return (expit(d / TAU) - difficult[:, None]) * (contrast - h*d) / (TAU*norm)


def local_fit(x, labels, paid, available, shared, old, ev, rng):
    w = shared.copy()
    hist = np.empty((EPOCHS, len(available)), np.int8)
    a, b = x[paid], x[available]
    targets = np.eye(2)[labels[paid]]
    if old is not None and len(b):
        difference = normalize(b @ shared) - normalize(b @ old)
        hard = ev[available] > ev[available].mean()
    for e in range(EPOCHS):
        if len(a):
            logits = a @ w
            p = expit(logits[:, 1] - logits[:, 0])
            grad = a.T @ (np.column_stack((1-p, p)) - targets)
            if old is not None and len(b):
                sample = rng.choice(len(b), len(a), replace=len(a)>len(b))
                g = align_grad(b[sample] @ w, difference[sample], hard[sample])
                grad += MU * b[sample].T @ g
            w -= LR * grad / len(a)
        hist[e] = (b @ w).argmax(axis=1)
    return w, variation(hist)


def apportion(counts, n):
    share = n * counts / counts.sum()
    quota = np.floor(share).astype(int)
    quota[np.argsort(quota - share, kind="stable")[:n-quota.sum()]] += 1
    assert quota.sum() == n and np.all(quota <= counts)
    return quota


def policy(X, buy, budget, pilot, seed, arm):
    n = len(X)
    x = np.column_stack(((X-X.mean(0))/np.maximum(X.std(0),1e-9),np.ones(n)))
    clients = X[:, :3].argmax(axis=1)
    labels = np.full(n, -1, int)
    labels[pilot] = buy(pilot, [0])[:, 0]
    rng = np.random.default_rng(seed)
    shared = rng.normal(0., .1, size=(x.shape[1], 2))
    previous = [None] * 3
    ev = np.zeros(n, int)
    dormant = np.zeros(n, bool)
    rounds = []
    for r in range(ROUNDS + 1):
        # One last training round incorporates the final purchased batch.
        missing = labels < 0
        wanted = int(budget / C[0]) - int((~missing).sum())
        batch = int(np.ceil(wanted / max(1, ROUNDS-r)))
        quotas = apportion(np.bincount(clients[missing], minlength=3), batch)
        agg = np.zeros_like(shared)
        actions = []
        for k, q in enumerate(quotas):
            ix = clients == k
            paid = np.flatnonzero(ix & ~missing)
            pool = ix & missing
            count = np.count_nonzero(pool & ~dormant)
            if count < 3*q:
                frozen = np.flatnonzero(pool & dormant)
                wake = max(q-count, int(np.ceil(.5*len(frozen))))
                dormant[rng.permutation(frozen)[:wake]] = False
            available = np.flatnonzero(pool & ~dormant)
            w, changes = local_fit(x, labels, paid, available, shared, previous[k], ev, rng)
            agg += len(paid)*w
            previous[k] = w
            ev[available] = changes
            if r == ROUNDS:
                continue
            if arm == 'chase':
                priority = -changes
            else:
                logits = x[available] @ w
                priority = np.abs(logits[:, 1]-logits[:, 0])
            choose = np.lexsort((rng.random(len(priority)), priority))[:q]
            ids = available[choose]
            actions.append(ids)
            dormant[available[changes == 0]] = True
        shared = agg / np.sum(~missing)
        if r < ROUNDS:
            ids = np.concatenate(actions)
            assert len(ids) == batch and np.all(labels[ids] == -1)
            labels[ids] = buy(ids, [0])[:, 0]
            rounds.append(dict(quota=quotas.tolist(), changes=ev[ids].tolist(),
                               dormant=int((dormant & (labels < 0)).sum())))
    pred = (x @ shared).argmax(axis=1)
    pred[labels >= 0] = labels[labels >= 0]
    return pred, rounds


def evaluate(key, x, z, frac, seed, arm):
    rng = np.random.default_rng(seed)
    pilot = rng.choice(len(x), PILOT, replace=False)
    rs = int(rng.integers(2**31))
    budget = int(len(x)*C[0]*frac)
    buy, seen, calls = acquire_oracle(z, budget)
    if arm == ARMS[2]:
        pred, info = uncertainty_verify(x, buy, C, budget, pilot, rs)
    else:
        pred, info = policy(x, buy, budget, pilot, rs, arm)
    gold = seen[:, 0]
    wrong = pred != z[:, 0]
    assert np.isin(pred, [0,1]).all() and not wrong[gold].any()
    assert not seen[:, 1:].any() and gold.sum() == int(budget/C[0])
    ids = [i for rows, sources in calls for i in rows]
    assert len(ids) == len(set(ids)) == gold.sum() and gold[pilot].all()
    return dict(panel=key, cap=frac, seed=seed, arm=arm, budget=budget, calls=calls,
                spent=int(gold.sum()*C[0]), paid_hash=digest(z[seen].tobytes()),
                trace=info, pred=pred.tolist(), errors=int(wrong.sum()))


def protocol():
    return dict(arms=ARMS, rounds=ROUNDS, epochs=EPOCHS, eta=LR, mu=MU, tau=TAU,
                draws=DRAWS, start=START, caps=FRACTIONS, pilot=PILOT,
                target='binary incident error, percentage wrong after verification',
                family='two comparisons x three caps; 20000 paired draw resamples; conditional on archive',
                source={p.name:digest(p.read_bytes()) for p in
                        (HERE/'run.py',BASE/'study.py',BASE/'pools.py',BASE/'protocol.json')})


def summarize(out):
    y = np.empty((DRAWS, 12, 3, 3))
    for d in range(DRAWS):
        with gzip.open(out/f'draw_{d:02}.jsonl.gz') as fp:
            a = [json.loads(line) for line in fp]
        assert len(a) == 108 and len(set(tuple(z['panel']) for z in a)) == 12
        for j, z in enumerate(a):
            assert (z['seed'], z['cap'], z['arm']) == (START+d, FRACTIONS[j//3%3], ARMS[j%3])
        y[d] = np.array([z['errors'] for z in a]).reshape(12, 3, 3)*100./146
    means = y.mean(axis=1)
    delta = means[:, :, 0:1] - means[:, :, 1:]
    idx = np.random.default_rng(410125).integers(DRAWS, size=(20000,DRAWS))
    boot = delta[idx].mean(axis=1)
    sd = boot.std(axis=0, ddof=1)
    crit = np.quantile(np.max(abs(boot-delta.mean(0))/np.maximum(sd,1e-12),axis=(1,2)),.95)
    with (out/'summary.csv').open('x') as f:
        w = csv.writer(f)
        w.writerow(['cap','spent','comparison','chase_error_pct','comparison_error_pct','diff_pp','low','high'])
        for j, frac in enumerate(FRACTIONS):
            for i, name in enumerate(ARMS[1:]):
                diff = delta[:,j,i].mean()
                tol = sd[j,i] * crit
                w.writerow([frac, int(frac*146)*40,name,means[:,j,0].mean(),means[:,j,i+1].mean(),
                            diff,diff-tol,diff+tol])
    print((out/'summary.csv').read_text())


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    (out/'design.json').write_bytes(encode(protocol()))
    data, receipt = pools()
    assert len(data)==12 and receipt==json.loads((BASE/'records/input_check.json').read_text())
    with threadpool_limits(limits=1):
        for i in range(DRAWS):
            file = f'draw_{i:02}.jsonl.gz'
            with gzip.open(BASE/'records'/file) as fp:
                ref = {(r['task'],r['view'],r['bank'],r['cap']):r for r in map(json.loads,fp)
                       if r['method']==ARMS[2]}
            assert len(ref)==36
            with gzip.GzipFile(str(out/file),'xb',mtime=0) as fp:
                for key,(x, z) in data.items():
                    for frac in FRACTIONS:
                        for arm in ARMS:
                            rec = evaluate(key,x,z,frac,START+i,arm)
                            if arm==ARMS[2]:
                                old=ref[(*key,frac)]
                                assert all(rec[k]==old[k] for k in ['calls','paid_hash','errors','spent','pred','seed'])
                            fp.write(encode(rec)+b'\n')
            print(i+1,'of',DRAWS,flush=True)
    summarize(out)
    (out/'hashes.json').write_bytes(encode({p.name:digest(p.read_bytes()) for p in out.iterdir()}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    run(p.parse_args().out)
