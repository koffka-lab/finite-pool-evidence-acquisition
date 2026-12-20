"""Check the exact masked-channel relaxation by a lower LP and full feasibility.

Uses all ordered world pairs. No symmetry reduction is imposed on the LP.
Dropping only KL gives an independent lower bound; a separate candidate is
checked against every original row including nonlinear KL. Equality of these
two values sandwiches the optimum. Exact rational arithmetic is used for
input, posterior floors, witnesses, analytical values and non-KL feasibility.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from itertools import product
import json
from math import prod
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.special import rel_entr
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOL = 1e-8
HALF = F(1, 2)
ZERO = F(0)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def risk(eta):
    return (1 - prod(1 - 2 * e for e in eta)) / 2


def attainable(eta, costs, G, delta):
    # Piecewise attainable policy formula from the frozen manuscript.
    r, C = risk(eta), sum(costs)
    if C >= G * (1 - 2*r):
        return G * (1 - 2*delta)
    if delta <= r:
        return G * (1 - delta/r) + C*delta/r
    return C * (HALF-delta)/(HALF-r)


def closed_form(eta, costs, G, delta):
    v = [1-2*e for e in eta]
    L, d = max(ZERO, 1-delta/max(eta)), 1-2*delta
    A = sum(c/t for c, t in zip(costs, v))
    z = L if A < G else d
    return G*L+(d-L)*min(G, A), z, [(d-z)/t for t in v], A


def frozen_cases(theory):
    spec = json.loads((theory/'frozen_verification_protocol.json').read_text())
    front = {c['name']: c for c in spec['frontier_cases']}
    for name, k in [('frontier_lp_checks', 60), ('fixed_confidence_separation', 12),
                    ('illustrative_frontier', 6)]:
        with (theory/'results'/(name+'.csv')).open(newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != k:
            raise ArithmeticError('Unexpected size of archived verification grid')
        for j, row in enumerate(rows):
            m, C, delta = int(row['m']), F(row['total_weak_cost_fraction']), F(row['delta_fraction'])
            if name == 'frontier_lp_checks':
                desc = front[row['name']]
                eta = tuple(map(F, desc['eta']))
                weights = tuple(map(F, desc['relative_cost']))
            else:
                desc = spec['fixed_confidence_cases' if name == 'fixed_confidence_separation' else name]
                eta = (F(desc['each_eta']),)*m
                weights = (F(1),)*m
            costs = tuple(C*x/sum(weights) for x in weights)
            if not (len(eta) == m == len(costs)):
                raise ArithmeticError('Inconsistent source dimensions')
            yield name, j+1, eta, costs, F(desc['gold']), delta, float(row['lp_value'])


def new_cases():
    # Include both threshold equalities and both sides of each threshold.
    # 4 unequal dictionaries x 4 prices x 5 deltas = 80 additional checks.
    for es in [('1/20','2/5'), ('1/1000','1/5','49/100'),
               ('1/20','1/8','1/7','1/6'), ('1/30','1/12','1/5','1/10','3/11')]:
        eta = tuple(map(F, es))
        G, r, e = F(7), risk(eta), max(eta)
        weights = tuple(F((j+1)**2, j+2) for j in range(len(es)))
        attained_break = G*(1-2*r)/sum(weights)
        relaxed_break = G/sum(w/(1-2*u) for w, u in zip(weights, eta))
        for j, scale in enumerate([attained_break/3, attained_break, relaxed_break, 2*relaxed_break]):
            for k, delta in enumerate([e/2, e, (e+r)/2, r, (r+HALF)/2]):
                yield ('unequal_'+str(len(es)), 5*j+k+1, eta,
                       tuple(w*scale for w in weights), G, delta, None)


def kl(p, q):
    return float(rel_entr(float(p),float(q)) + rel_entr(float(1-p), float(1-q)))


@lru_cache(None)
def pair_data(eta):
    """Enumerate partial outcome strings and actual two-world probabilities."""
    m = len(eta)
    worlds = list(product((0, 1), repeat=m))
    patterns = list(product((-1, 0, 1), repeat=m))  # -1 means unqueried
    laws, likelihood = [], []
    for w in worlds:
        transformed = w[1:] + (sum(w) % 2,)
        p = [1-e if z else e for e, z in zip(eta, transformed)]
        laws.append(p)
        likelihood.append([prod((t if o else 1-t for t, o in zip(p, pat) if o >= 0),
                                start=F(1)) for pat in patterns])
    pairs = []
    for i, wi in enumerate(worlds):
        for j, wj in enumerate(worlds):
            if wi[0] == wj[0]:
                continue
            beta = min(min(x, y)/(x+y) for x, y in zip(likelihood[i], likelihood[j]))
            tv = [abs(x-y) for x, y in zip(laws[i], laws[j])]
            div = [kl(x,y) for x, y in zip(laws[i], laws[j])]
            pairs.append((i,j,beta,tv,div))
    return pairs


def sandwich(group, idx, eta, costs, G, delta, history_lp):
    m, n = len(eta), 2**len(eta)
    B = G+sum(costs)
    H = m+1
    pairs = pair_data(eta)
    R, z, ns, A = closed_form(eta, costs, G, delta)
    V = attainable(eta, costs, G, delta)
    if history_lp is not None and abs(history_lp-float(V)) > TOL:
        raise ArithmeticError('Reconstructed parameters disagree with historical full LP')
    if (R<V) != (m>1 and A<G and 0<delta<HALF) or R>V:
        raise ArithmeticError('Gap criterion failed')
    score = sum(c*t for c, t in zip(costs, ns))+G*z
    if not (score == R <= B and sum(ns)+z <= H and all(0<=x<=1 for x in [z]+ns)):
        raise ArithmeticError('Tariff, horizon or box failure')
    # Endpoints check the continuous extension. At delta=0 the floors force
    # z=1 in each world and KL(0||0)=0; at delta=1/2 no queries are required.
    needed = kl(max(delta, 1-delta-z),delta)
    if not np.isfinite(needed):
        raise ArithmeticError('Invalid binary divergence at witness')
    kl_excess = 0.
    rr, cc, vv, rhs = [], [], [], []
    def le(entries, bound):
        for col, value in entries:
            if value:
                rr.append(len(rhs))
                cc.append(col)
                vv.append(float(value))
        rhs.append(float(bound))
    for i in range(n):
        base = i*H
        le([(base+k, 1) for k in range(H)], H)
        le([(base+k, c) for k,c in enumerate((*costs, G))], B)
    for i,j,beta,tv,div in pairs:
        floor = max(ZERO,1-delta/beta)
        i0, j0 = i*H, j*H
        le([(i0+m,-1)] + [(i0+k,-v) for k,v in enumerate(tv)], 2*delta-1)
        if i<j:
            le([(i0+m,-HALF),(j0+m,-HALF)], -floor)
        if z < floor or z+sum(x*y for x,y in zip(ns,tv)) < 1-2*delta:
            raise ArithmeticError('Posterior floor or TV failure')
        kl_excess = max(kl_excess, needed-sum(float(x)*y for x,y in zip(ns,div)))
    # Lower LP does not receive the formula, its candidate, the limiting
    # single-coordinate floor, or an auxiliary constraint forcing symmetry.
    mat = coo_matrix((vv,(rr,cc)),shape=(len(rhs),n*H)).tocsr()
    objective = np.tile(np.asarray([*costs,G],float),n)/n
    lp = linprog(objective,A_ub=mat,b_ub=rhs,bounds=(0.,1.),method='highs',
                 options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not lp.success:
        raise ArithmeticError(lp.message)
    abs_gap = abs(float(R)-lp.fun)
    violation = max(0., float((mat@lp.x-np.asarray(rhs)).max()),
                    float(-lp.x.min()), float(lp.x.max()-1))
    if max(kl_excess,abs_gap,violation)>TOL:
        raise ArithmeticError('Sandwich verification failed')
    return dict(group=group,row=idx,m=m,eta=' '.join(map(str,eta)),costs=' '.join(map(str,costs)),
                G=str(G),delta=str(delta),endpoint_extension=delta in (0, HALF),
                budget=str(B),horizon=H,worlds=n,ordered_pairs=len(pairs),linear_rows=len(rhs),
                variables=n*H,relaxation=str(R),attainable=str(V),strict=R<V,
                gold_inclusion=str(z),n=' '.join(map(str,ns)),lower_lp=float(lp.fun),
                abs_gap=abs_gap,kl_violation=kl_excess,lp_violation=violation,
                archival_history_lp=history_lp)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--theory',type=Path,default=ROOT/'novelty/theory')
    parser.add_argument('--output',type=Path,required=True,help='New directory')
    args=parser.parse_args()
    sources = ['frozen_verification_protocol.json','results/frontier_lp_checks.csv',
               'results/fixed_confidence_separation.csv','results/illustrative_frontier.csv']
    hashes={x:digest(args.theory/x) for x in sources}
    expected=json.loads((ROOT/'PACKAGE_INPUT_HASHES.json').read_text())
    if any(expected['novelty/theory/'+x]!=h for x,h in hashes.items()):
        raise ValueError('Historical input hash mismatch')
    old = list(frozen_cases(args.theory))
    extra = list(new_cases())
    rows = [sandwich(*case) for case in old+extra]
    meta=dict(archived_grid_rows=len(old),additional_unequal_rows=len(extra),
              total=len(rows),interior=sum(not r['endpoint_extension'] for r in rows),
              strict=sum(r['strict'] for r in rows),
              ordered_kl_checks=sum(r['ordered_pairs'] for r in rows),
              tolerance=TOL, direction='lower LP without KL, upper witness with every original constraint',
              python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__,
              files_sha256=hashes,verification_code_sha256=digest(Path(__file__)),
              **{'max_'+k:max(row[k] for row in rows) for k in ['abs_gap','kl_violation','lp_violation']})
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'checks.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    meta['checks_sha256']=digest(args.output/'checks.csv')
    (args.output/'summary.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print(json.dumps(meta,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
