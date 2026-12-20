"""One-shot centered matrix estimates for the paid finite-pool experiments.

A planner sees only public data and paid calibration history. It can call
best_local_plan with the same arguments as certified_core.best_local_plan.
The terminal choice, including the competing all-gold allocation, is made
before the unique production block. See proof.tex for the certificate.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'certified'))
import certified_core as core

SPLIT = .30
GUARD = 1e-12


@lru_cache(maxsize=256)
def factors(m):
    """Per-count factors for centered between-case variance and swap ranges."""
    n = np.arange(1, m+1, dtype=float)
    between = np.zeros(m)
    swap = np.zeros(m)
    if m > 1:
        between[:-1] = (m-n[:-1]) / (n[:-1]*(m-1))
        # Do not evaluate j=m. A census has no random index contribution.
        swap[:-1] = ((m-n[:-1])/n[:-1])**2 * np.cumsum(1/(m-n[:-1])**2)
    for x in (n, between, swap):
        x.setflags(write=False)
    return n, between, swap


def geometry(store, i):
    """Bounds on public features hold for every residual subset of this client."""
    if not hasattr(store, '_tight_geometry'):
        store._tight_geometry = {}
    if i not in store._tight_geometry:
        x = store.X_by_client[i]
        store._tight_geometry[i] = bounds(x.shape, x.tobytes())
    return store._tight_geometry[i]


@lru_cache(maxsize=32)
def bounds(shape, data):
    """Memoize only deterministic calculations on identical public matrices."""
    x = np.frombuffer(data, dtype=float).reshape(shape)
    L2 = float(np.max(np.einsum('ij,ij->i', x, x)))
    guard = GUARD * max(1., L2)
    b = 0. if np.all(x >= 0) else float((x @ x.T).min()) - guard
    return L2 + guard, b


def decoder(cache, i, a, h):
    """Public bounds for a particular centered weak decoder, by true tuple."""
    if not hasattr(cache, '_tight_decoders'):
        cache._tight_decoders = {}
    # Client dictionaries may be literally shared by the menu constructor.
    key = id(cache.menu.kernels[i]), a, h
    if key not in cache._tight_decoders:
        C = cache.C
        D = cache.bank[i][a][h].Z - 1/len(C)
        Q = np.stack([hyp[a] for hyp in cache.menu.kernels[i]])
        mu = D @ Q
        mu2 = np.sum(mu**2, axis=1)
        second = np.sum(D**2, axis=0) @ Q
        defect = np.linalg.norm(mu - (C-1/len(C)), axis=1).max(axis=1)
        gram = D.T @ D
        norms = gram.diagonal()
        sums = norms[:, None] + norms[None, :]
        cache._tight_decoders[key] = (D, mu2.max(axis=1) + GUARD,
            np.maximum(0., second - mu2).max(axis=1) + GUARD, defect + GUARD,
            sums, gram, float((sums-2*gram).max()))
    return cache._tight_decoders[key]


def design(store, p, C, cache, i, m, delta, a=-1, h=-1, support=()):
    """Return a plan template and the variance and tail arrays indexed by n-1."""
    N = len(store.X_by_client[i])
    w = float(p[i]) * m/N
    L2, b = geometry(store, i)
    if a < 0:
        D = C - 1/len(C)
        between, within, defect = 1-1/len(C), 0., 0.
        diameter2 = max(2*L2, 2*between*(L2-b))
        noise_diameter2 = 0.
        price = store.menu.gold_prices[i]
    else:
        if not support:
            raise ValueError('Weak source requires nonempty confidence support')
        D, between, within, defect, sums, gram, noise = decoder(cache, i, a, h)
        ix = list(support)
        defect = float(defect[ix].max())
        if defect > 1e-10:
            return None
        between, within = float(between[ix].max()), float(within[ix].max())
        # Positive decoder dot products use the lower feature dot bound.
        diameter2 = float((L2*sums - 2*np.minimum(b*gram, L2*gram)).max())
        noise_diameter2 = L2 * noise
        diameter2 += GUARD * max(1., diameter2)
        noise_diameter2 += GUARD * max(1., noise_diameter2)
        price = store.menu.prices[i, a]
    n, finite, swap = factors(m)
    V = w*w*L2*(between*finite + within/n)
    T = .5*math.log(1/delta)*w*w*(diameter2*swap + noise_diameter2/max(1, m))
    template = dict(kind='single', source=int(a), nominal=int(h), support=list(support),
        D=D, centered=True, bias=w*math.sqrt(L2)*defect, between=between, within=within,
        squared_norm_bound=L2, dot_lower=b, diameter_squared=diameter2,
        noise_diameter_squared=noise_diameter2, residual_count=m, weight=w)
    return template, V, T, float(price)


def row(spec, n, delta):
    template, V, T, price = spec
    v, t = (float(V[n-1]), float(T[n-1])) if n else (0., 0.)
    # The legacy stopping callback expects sqrt(sum(variance)/delta).
    # moment_variance records the actual second-moment bound separately.
    return dict(template, D=template['D'].tolist(), n=int(n), cost=price*n,
        moment_variance=v, tail_squared=t, variance=delta*(v/SPLIT + t/(1-SPLIT)))


def best_local_plan(store, p, C, cache, cal, i, target_variance,
                    production_sources, optimistic=False):
    """Minimize price under one client's share of the split squared radius.

    As in the original planner, optimistic singleton supports score actions
    only. A committed weak plan must cover the complete nonempty support.
    """
    delta = getattr(store, '_tight_delta', .02)
    N = len(store.X_by_client[i])
    m = N - len(store.known(i))
    # Bounds only involve the residual size because L and b hold for the
    # entire client. No case identity or acquired outcome is cached.
    supports = tuple((a, tuple(map(int, core.supports(cal, i, a))))
                     for a in production_sources)
    key = i, N, m, geometry(store, i), p[i], delta, target_variance, supports, optimistic
    if not hasattr(cache, '_tight_local'):
        cache._tight_local = {}
    if key in cache._tight_local:
        return cache._tight_local[key].copy()
    target = target_variance/delta
    options = []

    def consider(spec):
        if spec is None:
            return
        template, V, T, price = spec
        feasible = np.flatnonzero(V/SPLIT + T/(1-SPLIT) <= target)
        if len(feasible):
            n = int(feasible[0])+1
            options.append(((price*n, template['source'], template['nominal']), spec, n))

    gold = design(store, p, C, cache, i, m, delta)
    if not m:
        return row(gold, 0, delta)
    consider(gold)
    for a, support in supports:
        for h in support:
            evaluated = (h,) if optimistic else support
            consider(design(store, p, C, cache, i, m, delta, a, h, evaluated))
    _, spec, n = min(options, key=lambda z: z[0])
    result = row(spec, n, delta)
    cache._tight_local[key] = result
    return result.copy()


def gold_plan(store, p, C, epsilon, delta):
    """Cost-weighted allocation along a fixed ray with integer caps.

    Test the unsplit radius for every prefix of the ordered increments.
    This is a feasible design heuristic, without an integer optimality claim.
    """
    M = [len(store.X_by_client[i]) - len(store.known(i)) for i in range(len(p))]
    specs = [design(store, p, C, None, i, m, delta) for i, m in enumerate(M)]
    counts = np.minimum(M, 1)
    if max(M) > 1:
        scores, labels, dV, dT = [], [], [], []
        for i, (template, V, T, price) in enumerate(specs):
            if M[i] <= 1:
                continue
            scale = template['weight']*math.sqrt(template['squared_norm_bound']/price)
            scores.append(np.arange(2, M[i]+1)/scale)
            labels.append(np.full(M[i]-1, i, dtype=int))
            dV.append(np.diff(V))
            dT.append(np.diff(T))
        order = np.argsort(np.concatenate(scores), kind='stable')
        clients = np.concatenate(labels)[order]

        def totals(diffs, index):
            start = sum(s[index][0] for s in specs if len(s[index]))
            return np.maximum(0., np.r_[start, start+np.cumsum(np.concatenate(diffs)[order])])

        path = np.sqrt(totals(dV, 1)) + np.sqrt(totals(dT, 2))
        valid = np.flatnonzero(path <= epsilon-1e-9)
        used = int(valid[0]) if len(valid) else len(order)
        counts += np.bincount(clients[:used], minlength=len(M))
    plans = [row(spec, int(n), delta) for spec, n in zip(specs, counts)]
    # Independently re-evaluate the actual integer counts, including census.
    if radius(plans, delta, 'gold') > epsilon:
        plans = [row(spec, m, delta) for spec, m in zip(specs, M)]
    return plans


def radius(plans, delta, certificate):
    bias = sum(r['bias'] for r in plans)
    if certificate == 'gold':
        return (bias + math.sqrt(sum(r['moment_variance'] for r in plans))
                + math.sqrt(sum(r['tail_squared'] for r in plans)))
    return bias + math.sqrt(sum(r['variance'] for r in plans)/delta)


def execute(store, p, C, cache, epsilon, cfg, seed, planner=None, *, delta=None):
    """Run an optional paid planner, then commit once to the cheaper valid plan."""
    cpu, wall = time.process_time(), time.perf_counter()
    before = store.resources()
    C = np.asarray(C, float)
    if (store.ledger or store.epoch or len(p) != store.menu.n_clients
            or np.any(np.asarray(p) <= 0) or not np.isclose(sum(p), 1.)
            or C.ndim != 2 or C.shape[1] != store.menu.K or len(C) < 2
            or not np.all((C == 0) | (C == 1)) or not np.all(C.sum(axis=0) == 1)):
        raise ValueError('Require a fresh epoch-zero request, fixed weights and hard ontology')
    if delta is None:
        delta = cfg['moment_delta_per_epoch']
    risk = delta + (cfg['channel_delta']/2 if planner is not None else 0.)
    if not (0 < delta < 1 and 2*risk <= cfg['whole_run_delta']+1e-15
            and epsilon > 1e-9 and np.isfinite(epsilon)):
        raise ValueError('Invalid target radius or risk')
    if planner is not None and delta != cfg['moment_delta_per_epoch']:
        raise ValueError('Planner must respect the common moment risk')
    store._tight_delta = delta
    audits, supports, diagnostics = [], [], {}
    candidates = []

    def offer(plans, certificate):
        cost = float(sum(r['cost'] for r in plans))
        summary = dict(certificate=certificate, cost=cost, radius=radius(plans, delta, certificate))
        candidates.append((summary, plans))

    if planner is not None:
        if cache.menu is not store.menu or not np.array_equal(cache.C, C):
            raise ValueError('Correction cache does not match request')
        plans, used_delta, audits, supports, diagnostics = planner(
            store, p, C, cache, 'shared', epsilon, cfg, seed)
        if used_delta != delta or len(plans) != len(p):
            raise ValueError('Unexpected planner risk or number of clients')
        if any(r.get('centered') for r in plans):
            for i, r in enumerate(plans):
                if not r.get('centered') or r['residual_count'] != len(store.remaining(i)):
                    raise ValueError('Mismatched centered plan or residual population')
                a = r['source']
                if a >= 0 and (not supports[i][a] or
                               not set(supports[i][a]).issubset(r['support'])):
                    raise ValueError('Cannot commit an optimistic or vacuous correction')
            offer(plans, 'centered')
        else:
            offer(plans, 'native')
    offer(gold_plan(store, p, C, epsilon, delta), 'gold')
    summary, chosen = min((s for s in candidates if s[0]['radius'] <= epsilon),
                          key=lambda z: (z[0]['cost'], z[0]['radius']))
    diagnostics = dict(diagnostics, candidates=[s for s, _ in candidates])
    certificate = summary['certificate']
    production = summary['cost']
    census = sum(len(x)*g for x, g in zip(store.X_by_client, store.menu.gold_prices))
    cap = cfg['cumulative_cap_fractions'][0]*census
    committed_cost = store.total_cost + production
    success = bool(committed_cost <= cap + 1e-8)
    moment, streams = None, []
    if success:
        offset = 0.
        if certificate != 'native':
            # Only the residual features need centering. acquire_plan adds
            # the previously verified subtotal exactly, with uncentered C.
            u = np.full((len(C), 1), 1/len(C))
            for i, x in enumerate(store.X_by_client):
                offset += p[i]/len(x) * (u @ x[store.remaining(i)].sum(0, keepdims=True))
        moment, streams = core.acquire_plan(store, p, C, chosen, seed)
        moment += offset
        if abs(committed_cost-store.total_cost) > 1e-7:
            raise ArithmeticError('Production bill differs from precommitted tariff')
    if store.total_cost > cap + 1e-7:
        raise ArithmeticError('Pathwise cap violated')
    after = store.resources()
    return dict(success=success, action='fresh_production' if success else 'infeasible_within_cap',
        certificate=certificate, moment=None if moment is None else moment.tolist(),
        radius=summary['radius'], variance=sum(r.get('moment_variance', r['variance']) for r in chosen),
        tail_squared=sum(r.get('tail_squared', 0.) for r in chosen),
        bias=sum(r['bias'] for r in chosen), gold_only_estimate=all(
            r['kind']=='single' and r['source']<0 for r in chosen),
        moment_origin_epoch=store.epoch if success else None, local_plans=chosen,
        audits=audits, supports=supports, production_planned_cost=production,
        planned_complete_cost=committed_cost, cumulative_cap=cap,
        incremental_cost=after['total_cost']-before['total_cost'], total_cost=after['total_cost'],
        delta_m=delta, certificate_failure_allowance=cfg['whole_run_delta'],
        streams=streams, diagnostics=diagnostics,
        gold_count_total=after['new_gold_labels'], tool_count_total=after['fresh_tool_calls'],
        gold_cost_total=after['gold_cost'], tool_cost_total=after['tool_cost'],
        cpu_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall,
        logical_payload_bytes=after['serialized_bytes']-before['serialized_bytes'],
        ledger=store.ledger)
