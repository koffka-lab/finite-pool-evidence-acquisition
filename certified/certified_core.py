"""Executable paid cost-to-radius policies for a fixed finite target.

Only this file's evaluation wrapper may inspect provider truth. Policy functions
receive public features, the declared dictionary and paid provider methods.
No production outcome is observed until a complete certifiable plan is fixed.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent / 'vendor'))
from incident_world import IncidentWorld
from stochastic_evidence import PaidEvidenceStore
from stochastic_calibration import FiniteCalibration
from stochastic_moments import make_correction_bank
from family_unknown_evidence import build_unknown_family_menu


POLICIES = ('gold', 'fixed_family', 'fixed_cheap', 'fixed_medium',
            'fixed_deep', 'shared', 'no_transfer', 'no_weak_retention',
            'covariance_rectifier')
FIXED = {'fixed_family': 0, 'fixed_cheap': 1,
         'fixed_medium': 2, 'fixed_deep': 3}


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(str((a.shape, str(a.dtype))).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def task_information(posterior, likelihood, groups):
    """Mutual information about a declared task-equivalence class."""
    posterior = np.asarray(posterior, float)
    likelihood = np.asarray(likelihood, float)
    joint = np.zeros((max(groups) + 1, likelihood.shape[1]))
    np.add.at(joint, groups, posterior[:, None] * likelihood)
    gx, ux = joint.sum(1), joint.sum(0)
    denom = gx[:, None] * ux[None, :]
    positive = joint > 0
    return max(0., float(np.sum(joint[positive] *
                              np.log(joint[positive] / denom[positive]))))


class SeparateCalibration:
    """Same LR construction, with independent source confidence funding."""
    def __init__(self, menu, delta_Q=.01, epochs=2, epoch=0):
        self.menu, self.epoch = menu, epoch
        self.loglik = np.zeros((menu.n_clients, menu.n_sources, menu.n_hypotheses))
        self.max_e = np.zeros_like(self.loglik)
        self.delta = delta_Q / (epochs * menu.n_clients * menu.n_sources)
        self.seen = set()

    def update(self, r):
        key = (r.store_id, r.epoch, r.call_id)
        if (key in self.seen or not r.predictable or not r.fresh or
                r.menu_sha256 != self.menu.sha256 or r.epoch != self.epoch):
            raise ValueError('Invalid or reused calibration receipt')
        self.seen.add(key)
        p = np.array([q[r.source][r.outcome, r.label]
                      for q in self.menu.kernels[r.client]])
        self.loglik[r.client, r.source] += np.log(p)
        v = self.loglik[r.client, r.source]
        self.max_e[r.client, r.source] = np.maximum(
            self.max_e[r.client, r.source], logsumexp(v) - math.log(len(v)) - v)

    def confidence(self, i, a):
        return tuple(np.flatnonzero(self.max_e[i, a] < math.log(1 / self.delta)))

    def posterior(self, i, a):
        v = self.loglik[i, a]
        return np.exp(v - logsumexp(v))


def supports(cal, i, a):
    return cal.confidence(i, a) if isinstance(cal, SeparateCalibration) else cal.confidence(i)


def posterior(cal, i, a):
    return cal.posterior(i, a) if isinstance(cal, SeparateCalibration) else cal.posterior(i)


class CorrectionCache:
    """Public matrices only. Kernels are identical across these clients."""
    def __init__(self, menu, C):
        self.menu, self.C = menu, C
        self.bank = make_correction_bank(menu, C)
        self.stats = {}
        for a in range(menu.n_sources):
            for h, corr in enumerate(self.bank[0][a]):
                D = corr.Z
                mu = np.stack([D @ q[a] for q in menu.kernels[0]])
                mu2 = np.sum(mu * mu, axis=1)
                second = np.stack([np.sum(D * D, axis=0) @ q[a]
                                   for q in menu.kernels[0]])
                self.stats[a, h] = {
                    'mu': mu, 'mu2': mu2,
                    'noise': np.maximum(0., second - mu2),
                    'defect': np.linalg.norm(mu - C[None], axis=1).max(1)}


def local_geometry(store, p, i):
    x = store.X_by_client[i]
    bank = store.known(i)
    ids = store.remaining(i)
    N, M = len(x), len(ids)
    alpha = M / N
    meanx2 = float(np.mean(np.sum(x[ids] ** 2, axis=1))) if M else 0.
    B = float(np.linalg.norm(x[ids],axis=1).max()) if M else 0.
    return {'N': N, 'M': M, 'alpha': alpha, 'scale': (p[i] * alpha) ** 2 * meanx2, 'B':B,
            'remaining': ids, 'known': bank, 'meanx2': meanx2}


def variance_coefficients(geometry, between, within):
    M, scale = geometry['M'], geometry['scale']
    if M <= 1:
        return scale * within, 0.
    return scale * (M / (M - 1) * between + within), scale * between / (M - 1)


def minimum_count(geometry, between, within, target_variance):
    M = geometry['M']
    if not M:
        return 0, 0.
    a, b = variance_coefficients(geometry, between, within)
    if max(0., a / M - b) > target_variance + 1e-15:
        return None
    n = max(1, int(math.ceil(a / max(target_variance + b, 1e-300) - 1e-10)))
    n = min(M, n)
    v = max(0., a / n - b)
    while v > target_variance + 1e-15 and n < M:
        n += 1
        v = max(0., a / n - b)
    return n, v


def best_local_plan(store, p, C, cache, cal, i, target_variance,
                    production_sources, optimistic=False):
    """Minimum tariff in the declared equal-variance, single-source library.

    Corrections must have zero defect on the entire relevant confidence set.
    Perfect-channel costs are planning scores for the current remaining pool,
    not lower bounds after arbitrary additional gold retention.
    """
    geom = local_geometry(store, p, i)
    if not geom['M']:
        return {'kind': 'single', 'source': -1, 'nominal': -1, 'n': 0,
                'variance': 0., 'bias': 0., 'cost': 0., 'support': [], 'D': C.tolist()}
    ng, vg = minimum_count(geom, 1., 0., target_variance)
    rows = [{'kind': 'single', 'source': -1, 'nominal': -1, 'n': ng,
             'variance': vg, 'bias': 0., 'cost': ng * float(store.menu.gold_prices[i]),
             'support': [], 'D': C.tolist(), 'between': 1., 'within': 0.}]
    for a in production_sources:
        sup = tuple(map(int, supports(cal, i, a)))
        if not sup:
            continue
        for h in sup:
            stat = cache.stats[a, h]
            evaluated = (h,) if optimistic else sup
            ix = np.asarray(evaluated, int)
            defect = float(stat['defect'][ix].max())
            if defect > 1e-10:
                continue
            between = float(stat['mu2'][ix].max()) + 1e-12
            within = float(stat['noise'][ix].max()) + 1e-12
            out = minimum_count(geom, between, within, target_variance)
            if out is None:
                continue
            n, v = out
            rows.append({'kind': 'single', 'source': a, 'nominal': int(h), 'n': n,
                         'variance': v, 'bias': p[i] * geom['alpha'] * geom['B'] * (defect + 1e-12),
                         'cost': n * float(store.menu.prices[i, a]),
                         'support': list(evaluated), 'D': cache.bank[i][a][h].Z.tolist(),
                         'between': between, 'within': within})
    return min(rows, key=lambda r: (r['cost'], r['source'], r['nominal']))


def choose_audit(store, cal, i, room, rng, C, allowed_sources=tuple(range(4))):
    menu, known = store.menu, store.known(i)
    # In this dictionary the coarse task discards the within-family permutation.
    nperm = len(menu.manifest['permutations'])
    groups = np.arange(menu.n_hypotheses) // nperm if len(C) == 4 else np.arange(menu.n_hypotheses)
    anchors = {}
    for j, y in sorted(known.items()):
        anchors.setdefault(y, j)
    actions = []
    counts = np.ones(menu.K)
    for y in known.values():
        counts[y] += 1
    label_prior = counts / counts.sum()
    for a in allowed_sources:
        prior = posterior(cal, i, a)
        gains = np.array([task_information(prior, np.stack([q[a][:, y]
                         for q in menu.kernels[i]]), groups) for y in range(menu.K)])
        for y, j in anchors.items():
            cost = float(menu.prices[i, a])
            if cost <= room + 1e-9:
                actions.append((gains[y] / cost, gains[y], -cost, -a, -j, j, a, 'refresh'))
        cost = float(menu.gold_prices[i] + menu.prices[i, a])
        if len(store.remaining(i)) and cost <= room + 1e-9:
            gain = float(label_prior @ gains)
            actions.append((gain / cost, gain, -cost, -a, -len(store.X_by_client[i]),
                            None, a, 'new_anchor'))
    if not actions:
        return None
    best = max(actions, key=lambda z: z[:5])
    if best[0] <= 1e-14:
        return None
    j = int(rng.choice(store.remaining(i))) if best[5] is None else int(best[5])
    return j, best[6], best[7], float(best[1]), float(-best[2])


def plan_channel_policy(store, p, C, cache, policy, epsilon, cfg, seed):
    epoch, I = store.epoch, store.menu.n_clients
    structurally_gold = policy == 'gold' or (policy == 'fixed_family' and len(C) == store.menu.K)
    delta_m = cfg['gold_delta_per_epoch'] if structurally_gold else cfg['moment_delta_per_epoch']
    # Guard against a floating-point boundary when summing numerical defects.
    local_target = delta_m * (epsilon - 1e-9) ** 2 / I
    cal = (SeparateCalibration(store.menu, cfg['channel_delta'], 2, epoch)
           if policy == 'no_transfer' else FiniteCalibration(
               store.menu, delta_Q=cfg['channel_delta'], max_epochs=2, epoch=epoch))
    production = () if structurally_gold else ((FIXED[policy],) if policy in FIXED else tuple(range(4)))
    audit_rows = []
    all_cost = np.array([sum(r['price'] for r in store.ledger if r.get('client') == i)
                         for i in range(I)])
    caps = np.array([cfg['cumulative_cap_fractions'][epoch] * len(x) * g
                     for x, g in zip(store.X_by_client, store.menu.gold_prices)])
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 640221]))
    for i in range(I):
        if structurally_gold:
            continue
        start = all_cost[i]
        audit_room = cfg['audit_share'] * max(0., caps[i] - start)
        for _ in range(cfg['audit_cap_per_client_epoch']):
            now = best_local_plan(store, p, C, cache, cal, i, local_target, production)
            optimistic = best_local_plan(store, p, C, cache, cal, i, local_target, production, True)
            room = min(caps[i] - all_cost[i], audit_room - (all_cost[i] - start))
            allowed = tuple(range(4))
            if policy == 'no_transfer':
                # A source-specific observation cannot improve another source.
                # Do not spend its audits unless that source could compete here.
                allowed = tuple(a for a in production if best_local_plan(
                    store,p,C,cache,cal,i,local_target,(a,),True)['cost']
                    + float(store.menu.prices[i,a]) < now['cost'] - 1e-9)
            proposal = choose_audit(store, cal, i, room, rng, C, allowed)
            if proposal is None:
                break
            j, a, kind, gain, price = proposal
            # New evidence competes with the current admissible terminal action.
            # This is a bounded optimistic-cost / information rule, not Bellman optimality.
            if now['cost'] - optimistic['cost'] <= price + 1e-9:
                break
            if optimistic['cost'] + price > caps[i] - all_cost[i] + 1e-9:
                break
            receipt = store.audit(i, j, a)
            cal.update(receipt)
            actual = receipt.gold_price + receipt.tool_price
            all_cost[i] += actual
            audit_rows.append({'client': i, 'case': j, 'source': a, 'kind': kind,
                               'price': actual, 'information': gain,
                               'terminal_cost_before': now['cost'],
                               'optimistic_terminal_cost_before': optimistic['cost'],
                               'survivors': list(map(int, supports(cal, i, a)))})
    if structurally_gold:
        local = globally_allocated_gold(store,p,C,delta_m*(epsilon-1e-9)**2)
    else:
        local = [best_local_plan(store, p, C, cache, cal, i, local_target, production) for i in range(I)]
    all_supports = [[list(map(int, supports(cal, i, a))) for a in range(4)] for i in range(I)]
    return local, delta_m, audit_rows, all_supports, {'planner':
        'globally cost-allocated certified gold' if structurally_gold else
        'equal-client-variance minimum-tariff single-source library'}


def allocate_counts(a, b, costs, M, target):
    """Continuous minimum-cost allocation for fixed coefficients; ceil counts.

    The valid variance is sum(a_g/n_g-b_g). Finite caps are enforced exactly.
    """
    a, b, costs = map(lambda x: np.asarray(x, float), (a, b, costs))
    M = np.asarray(M, float)
    if np.sum(np.maximum(0., a / M - b)) > target + 1e-15:
        return None
    direction = np.sqrt(np.maximum(a, 0.) / costs)
    def candidate(k):
        n = np.minimum(M,np.maximum(1.,k * direction))
        return n, float(np.maximum(0., a / n - b).sum())
    lo, hi = 0., 1.
    while candidate(hi)[1] > target and hi < 1e16:
        hi *= 2
    for _ in range(45):
        mid = (lo + hi) / 2
        if candidate(mid)[1] <= target:
            hi = mid
        else:
            lo = mid
    n = np.minimum(M, np.maximum(1, np.ceil(candidate(hi)[0] - 1e-10))).astype(int)
    v = float(np.maximum(0., a / n - b).sum())
    if v > target + 1e-12:
        raise ArithmeticError('Rounded allocation violates its variance target')
    return n, v, float(n @ costs)


def globally_allocated_gold(store,p,C,target):
    geometry=[local_geometry(store,p,i) for i in range(store.menu.n_clients)]
    active=[i for i,g in enumerate(geometry) if g['M']]
    ab=[variance_coefficients(geometry[i],1.,0.) for i in active]
    allocation=allocate_counts([v[0] for v in ab],[v[1] for v in ab],
        [store.menu.gold_prices[i] for i in active],[geometry[i]['M'] for i in active],target) if active else None
    rows=[]
    for i,g in enumerate(geometry):
        if i in active:
            pos=active.index(i);n=int(allocation[0][pos]);a,b=ab[pos]
            v=max(0.,a/n-b)
        else:n,v=0,0.
        rows.append({'kind':'single','source':-1,'nominal':-1,'n':n,
            'variance':v,'bias':0.,'cost':n*float(store.menu.gold_prices[i]),
            'support':[],'D':C.tolist(),'between':1.,'within':0.,
            'global_gold_allocation':True})
    return rows


def rectifier_candidate(store, p, C, cache, cal, i, cov, nominals, subset,
                        target, iterations):
    """Alternating learned-covariance powers and certified stream allocation."""
    geom = local_geometry(store, p, i)
    if not geom['M']:
        return None
    S = list(subset)
    sup = np.array(supports(cal, i, 0), int)
    if not len(sup):
        sup = np.arange(store.menu.n_hypotheses)
    stat = [cache.stats[a, nominals[a]] for a in S]
    mu = np.stack([s['mu'][sup] for s in stat])
    noise = np.stack([s['noise'][sup] for s in stat])
    between_proxy = np.array([s['mu2'][sup].max() for s in stat])
    within_proxy = np.array([s['noise'][sup].max() for s in stat])
    ix = np.array(S) + 1
    cpp, cpy = cov[np.ix_(ix, ix)], cov[ix, 0]
    lam = np.clip(np.linalg.solve(cpp + 1e-10 * np.eye(len(S)), cpy), -2., 2.)
    best = None
    for _ in range(iterations):
        residual_mean = C[None] - np.einsum('a,ahrk->hrk', lam, mu)
        between0 = float(np.sum(residual_mean ** 2, axis=1).max()) + 1e-12
        within0 = float(np.einsum('a,ahk->hk', lam ** 2, noise).max()) + 1e-12
        ab = [variance_coefficients(geom, between0, within0)]
        ab += [variance_coefficients(geom, l*l*(b+1e-12), l*l*(w+1e-12))
               for l, b, w in zip(lam, between_proxy, within_proxy)]
        costs = [float(store.menu.gold_prices[i] + store.menu.prices[i, S].sum())]
        costs += store.menu.prices[i, S].tolist()
        allocation = allocate_counts([v[0] for v in ab], [v[1] for v in ab], costs,
                                     geom['M'], target)
        if allocation is None:
            # Smaller powers lower stochastic census noise and may become feasible.
            lam *= .5
            continue
        counts, variance, cost = allocation
        row = {'kind': 'rectifier', 'source': S, 'nominal': [int(nominals[a]) for a in S],
               'lambda': lam.tolist(), 'counts': counts.tolist(), 'variance': variance,
               'bias': 0., 'cost': cost, 'support': sup.tolist(),
               'D': [cache.bank[i][a][nominals[a]].Z.tolist() for a in S],
               'between_residual': between0, 'within_residual': within0,
               'between_proxy': between_proxy.tolist(), 'within_proxy': within_proxy.tolist(),
               'variance_a': [v[0] for v in ab], 'variance_b': [v[1] for v in ab]}
        if best is None or row['cost'] < best['cost']:
            best = row
        # Trace-covariance minimizer for this frozen stream allocation. It is a
        # planning estimate; the bound above is recomputed for every new power.
        ratio = counts[0] / counts[1:]
        newlam = np.linalg.solve(cpp + np.diag(np.diag(cpp) * ratio) +
                                 1e-10 * np.eye(len(S)), cpy)
        lam = np.clip(newlam, -2., 2.)
    return best


def plan_covariance(store, p, C, cache, epsilon, cfg, seed):
    I, epoch = store.menu.n_clients, store.epoch
    cal = FiniteCalibration(store.menu, delta_Q=cfg['channel_delta'], max_epochs=2, epoch=epoch)
    delta_m = cfg['moment_delta_per_epoch']
    target = delta_m * (epsilon - 1e-9) ** 2 / I
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 640223]))
    rows, audit_rows, diagnostics = [], [], []
    for i in range(I):
        U = store.remaining(i)
        n = min(cfg['covariance_pilot_per_client'], len(U))
        ids = rng.choice(U, n, replace=False)
        outcomes = np.empty((n, 4), int)
        labels = None
        for a in range(4):
            receipts = store.audit_many(i, ids, a)
            for j, r in enumerate(receipts):
                cal.update(r)
                outcomes[j, a] = r.outcome
                audit_rows.append({'client': i, 'case': r.case, 'source': a,
                                   'kind': 'covariance_uniform_pilot',
                                   'price': r.gold_price + r.tool_price})
            labels = np.array([r.label for r in receipts], int)
        # All decoder choices, covariance entries and powers use paid pilot only.
        nominals = [int(np.argmax(cal.posterior(i))) for _ in range(4)]
        mats = [C[:, labels].T]
        mats += [cache.bank[i][a][nominals[a]].Z[:, outcomes[:, a]].T for a in range(4)]
        z = np.stack([m[:, :, None] * store.X_by_client[i][ids, None, :] for m in mats], axis=1)
        flat = z.reshape(n, 5, -1)
        centered = flat - flat.mean(0, keepdims=True) if n else flat
        cov = np.einsum('nag,nbg->ab', centered, centered) / max(1, n - 1)
        shrink = cfg['covariance_shrinkage']
        cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov)) + 1e-10 * np.eye(5)
        choices = [best_local_plan(store, p, C, cache, cal, i, target, ())]
        for size in range(1, 5):
            for S in itertools.combinations(range(4), size):
                candidate = rectifier_candidate(store, p, C, cache, cal, i, cov, nominals,
                                                 S, target, cfg['covariance_iterations'])
                if candidate is not None:
                    choices.append(candidate)
        chosen = min(choices, key=lambda r: (r['cost'], str(r['source'])))
        rows.append(chosen)
        diagnostics.append({'client': i, 'pilot_ids': ids.tolist(), 'pilot_n': n,
                            'nominal_decoders': nominals, 'trace_covariance': cov.tolist(),
                            'eligible_candidates': len(choices), 'chosen_kind': chosen['kind'],
                            'chosen_cost': chosen['cost']})
    all_supports = [[list(map(int, cal.confidence(i))) for _ in range(4)] for i in range(I)]
    return rows, delta_m, audit_rows, all_supports, {
        'planner': 'funded trace-covariance powers plus certified stream allocation',
        'diagnostics': diagnostics,
        'not_original_MultiPPI': True,
        'restrictions': 'one paired gold-plus-subset stream and independent singleton proxy streams; 15 subsets; common scalar coefficient per matrix proxy; fixed alternation count'}


def acquire_plan(store, p, C, plans, seed):
    """Independent SRS streams after the complete plan has been committed."""
    exact, remaining = np.zeros((len(C), store.X_by_client[0].shape[1])), None
    streams = []
    for i, plan in enumerate(plans):
        X, bank, U = store.X_by_client[i], store.known(i), store.remaining(i)
        N, M = len(X), len(U)
        if bank:
            ids = np.array(sorted(bank), int)
            yy = np.array([bank[int(j)] for j in ids])
            exact += p[i] / N * C[:, yy] @ X[ids]
        if not M:
            continue
        alpha = M / N
        if plan['kind'] == 'single':
            a, n = plan['source'], plan['n']
            rng = np.random.default_rng(np.random.SeedSequence([seed, store.epoch, i, a + 1, 640229]))
            ids = rng.choice(U, n, replace=False)
            out = (store.gold(i, ids, phase='committed_production', retain=False) if a < 0
                   else store.tools(i, ids, a, phase='committed_production').outcomes)
            D = np.asarray(plan['D'])
            exact += p[i] * alpha / n * D[:, out] @ X[ids]
            streams.append({'client': i, 'kind': 'single', 'source': a,
                            'count': n, 'ids_sha256': array_hash(ids), 'outcomes_sha256': array_hash(out)})
        else:
            S, lam, counts = plan['source'], np.array(plan['lambda']), plan['counts']
            Ds = list(map(np.asarray, plan['D']))
            rng = np.random.default_rng(np.random.SeedSequence([seed, store.epoch, i, 30, 640229]))
            ids = rng.choice(U, counts[0], replace=False)
            yy = store.gold(i, ids, phase='committed_rectifier_gold', retain=False)
            values = C[:, yy].copy()
            for a, l, D in zip(S, lam, Ds):
                out = store.tools(i, ids, a, phase='committed_rectifier_paired_proxy').outcomes
                values -= l * D[:, out]
            exact += p[i] * alpha / counts[0] * values @ X[ids]
            streams.append({'client': i, 'kind': 'paired_residual', 'sources': S,
                            'count': counts[0], 'ids_sha256': array_hash(ids)})
            for a, l, D, n in zip(S, lam, Ds, counts[1:]):
                rng = np.random.default_rng(np.random.SeedSequence([seed, store.epoch, i, a + 40, 640229]))
                ids = rng.choice(U, n, replace=False)
                out = store.tools(i, ids, a, phase='committed_rectifier_proxy_only').outcomes
                exact += p[i] * alpha * l / n * D[:, out] @ X[ids]
                streams.append({'client': i, 'kind': 'proxy_only', 'source': a,
                                'count': n, 'ids_sha256': array_hash(ids)})
    store.retain_pending()
    return exact, streams


def execute_policy(store, p, C, cache, policy, epsilon, cfg, seed, previous):
    """One requested certificate, at most one fresh production block per epoch."""
    cpu, wall = time.process_time(), time.perf_counter()
    before = store.resources()
    ledger_start = len(store.ledger)
    # Only weak statistics are disabled. A gold-only certified estimate is retained.
    reusable = previous is not None and previous['success'] and previous['radius'] <= epsilon
    if reusable and (policy != 'no_weak_retention' or previous['gold_only_estimate']):
        record = {k: previous[k] for k in ('moment', 'radius', 'variance', 'bias',
                   'gold_only_estimate', 'moment_origin_epoch')}
        record.update(success=True, action='retain', local_plans=[], audits=[], supports=[],
                      production_planned_cost=0., incremental_cost=0.,
                      total_cost=before['total_cost'], certificate_failure_allowance=cfg['whole_run_delta'],
                      cumulative_cap=cfg['cumulative_cap_fractions'][store.epoch]*sum(
                          len(x)*g for x,g in zip(store.X_by_client,store.menu.gold_prices)),
                      planned_complete_cost=before['total_cost'],
                      gold_count_total=before['new_gold_labels'],tool_count_total=before['fresh_tool_calls'],
                      gold_cost_total=before['gold_cost'],tool_cost_total=before['tool_cost'],
                      cpu_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-wall,
                      logical_payload_bytes=0, ledger=[])
        return record
    if policy == 'covariance_rectifier':
        plans, delta_m, audits, sups, diagnostics = plan_covariance(store, p, C, cache, epsilon, cfg, seed)
    else:
        plans, delta_m, audits, sups, diagnostics = plan_channel_policy(
            store, p, C, cache, policy, epsilon, cfg, seed)
    production = float(sum(r['cost'] for r in plans))
    variance, bias = sum(r['variance'] for r in plans), sum(r['bias'] for r in plans)
    radius = bias + math.sqrt(variance / delta_m)
    census = sum(len(x) * g for x, g in zip(store.X_by_client, store.menu.gold_prices))
    cap = cfg['cumulative_cap_fractions'][store.epoch] * census
    moment, streams = None, []
    succeeds = store.total_cost + production <= cap + 1e-8 and radius <= epsilon + 1e-10
    before_production = store.total_cost
    if succeeds:
        moment, streams = acquire_plan(store, p, C, plans, seed)
        if abs((store.total_cost - before_production) - production) > 1e-7:
            raise ArithmeticError('Actual production tariff differs from its commitment')
    if store.total_cost > cap + 1e-7:
        raise ArithmeticError('Pathwise cumulative cap violated')
    after = store.resources()
    return {'success': bool(succeeds), 'action': 'fresh_production' if succeeds else 'infeasible_within_cap',
            'moment': None if moment is None else moment.tolist(), 'radius': radius,
            'variance': variance, 'bias': bias,
            'gold_only_estimate': all(r['kind']=='single' and r['source']<0 for r in plans),
            'moment_origin_epoch': store.epoch if succeeds else None,
            'local_plans': plans, 'audits': audits, 'supports': sups,
            'production_planned_cost': production, 'planned_complete_cost': before_production + production,
            'cumulative_cap': cap, 'incremental_cost': after['total_cost']-before['total_cost'],
            'total_cost': after['total_cost'], 'delta_m': delta_m,
            'certificate_failure_allowance': cfg['whole_run_delta'],
            'streams': streams, 'diagnostics': diagnostics,
            'gold_count_total': after['new_gold_labels'], 'tool_count_total': after['fresh_tool_calls'],
            'gold_cost_total': after['gold_cost'], 'tool_cost_total': after['tool_cost'],
            'cpu_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-wall,
            'logical_payload_bytes': after['serialized_bytes']-before['serialized_bytes'],
            'ledger': store.ledger[ledger_start:]}


def make_world(seed, cfg):
    """Evaluator setup. Truth returned separately and never passed into planners."""
    world = IncidentWorld(seed)
    X = tuple(pool.features for pool in world.public_train)
    p = np.full(8, 1/8)
    prices = np.array([pool.source_prices[0]/40 for pool in world.public_train])
    menu = build_unknown_family_menu(8, price_multipliers=prices,
        family_rates=cfg['family_rates'], fine_profiles=cfg['fine_profiles'])
    labels = world.evaluator_labels('train')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 640227]))
    h0 = rng.integers(menu.n_hypotheses, size=8)
    # Public scheduled change, no target change, guaranteed different profile/permutation.
    nperm = len(menu.manifest['permutations'])
    h1 = ((1 - h0 // nperm) * nperm + (h0 % nperm + 1) % nperm)
    metadata = {'feature_hash': array_hash(*X), 'target_labels_hash': array_hash(*labels),
                'menu_sha256': menu.sha256, 'true_hypotheses': [h0.tolist(), h1.tolist()],
                'gold_census_tariff': float(sum(len(x)*g for x,g in zip(X,menu.gold_prices))),
                'target_invariance': True, 'fixed_client_weights': p.tolist()}
    return X, p, menu, labels, (h0,h1), metadata
