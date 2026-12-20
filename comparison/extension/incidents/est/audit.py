"""Independent follow-up of a locked scalar at one or five scheduled looks."""
from functools import lru_cache
from math import comb
from pathlib import Path
import sys

import numpy as np

REC = Path(__file__).resolve().parents[3] / 'recorded'
sys.path.insert(0, str(REC))
from study import C, acquire_oracle
from verification import CAP, EPS, N, limits, locked_audit


@lru_cache(None)
def final_limits(M, n):
    """Central 95% exact confidence set endpoints for one fixed sample size."""
    if not 0 <= n <= M:
        raise ValueError('Invalid sample size')
    den = comb(M, n)
    lo, hi = [M+1]*(n+1), [-1]*(n+1)
    for K in range(M+1):
        left = 0
        for x in range(max(0, n+K-M), min(n, K)+1):
            mass = comb(K, x)*comb(M-K, n-x)
            if min(left+mass, den-left)*40 > den:
                lo[x] = min(lo[x], K)
                hi[x] = max(hi[x], K)
            left += mass
        if left != den:
            raise ArithmeticError('Incomplete sampling distribution')
    if any(a > b for a,b in zip(lo,hi)):
        raise ArithmeticError('Empty set')
    return lo, hi


def final_audit(est, known, spent, buy, permutation):
    """Check deterministic feasibility, then spend all affordable gold at once."""
    if not np.isfinite(est) or not 0 <= spent <= CAP:
        raise ValueError('Invalid estimate or expense')
    rows = permutation[~np.isin(permutation, list(known))]
    M = len(rows)
    n = min(M, int((CAP-spent)//C[0]))
    base = int(sum(known.values()))
    results, path = {}, []
    for k in sorted({0, n}):
        x = int(buy(rows[:k], [0]).sum()) if k else 0
        lo, hi = final_limits(M, k)
        low, high = base + lo[x], base + hi[x]
        radius = max(est-low/N, high/N-est)
        step = dict(sample=k, observed=x, lo=low, hi=high,
                    tariff=int(spent+k*C[0]), radius=radius)
        path.append(step)
        for eps in EPS:
            if eps not in results and (radius <= eps or k == n):
                results[eps] = dict(step, success=bool(radius <= eps))
        if len(results) == len(EPS):
            break
    return dict(path=path, results=results)


def audit(est, seen, spent, D, seed, looks, *, receipt=None):
    """One fresh follow-up ledger per design. Charge each radius its own prefix."""
    if D.shape != (N,len(C)) or seen.shape != D.shape or seen.sum(0) @ C != spent:
        raise ValueError('Inconsistent initial ledger')
    known = {int(j):float(D[j,0]) for j in np.flatnonzero(seen[:,0])}
    perm = np.random.default_rng([seed,907152]).permutation(N)
    buy, paid, trace = acquire_oracle(D, CAP-spent)
    fn = {1:final_audit, 5:locked_audit}[looks]
    rec = fn(float(est), known, int(spent), buy, perm)
    if (seen & paid).any() or (seen | paid).sum(0) @ C > CAP:
        raise ValueError('Overlapping purchases or excess follow-up charge')
    if receipt is not None:
        receipt.update(path=rec['path'], order=[r for ids,_ in trace for r in ids])
    return rec['results']
