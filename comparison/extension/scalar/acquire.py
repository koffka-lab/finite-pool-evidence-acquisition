"""Repeat the paid adaptive requests at two hard caps. See README.md."""
import os
# The threaded libraries below are also limited individually. Honor a host's
# existing affinity mask when pinning command-line replay on Linux.
if hasattr(os,'sched_setaffinity'):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse
import copy
import hashlib
import json
import lzma
import math
import sys
import time
import types

HERE = Path(__file__).resolve().parent
CMP = HERE.parents[1]
sys.path.insert(0, str(CMP / 'certified_run'))
from experiment import protocol, core, np, threadpool_limits, encoded

EPS = .10
CAPS = (.10, .25)
PILOT = 32
LOCK = CMP / 'certified_run/protocol.json'


def make_planner():
    """Memoize a pure information calculation. Cache no observations."""
    memo = {}
    def information(prior, likelihood, groups):
        key = (prior.tobytes(), likelihood.shape, likelihood.tobytes(), groups.tobytes())
        if key not in memo:
            memo[key] = core.task_information(prior, likelihood, groups)
        return memo[key]
    def with_globals(fn, **new):
        return types.FunctionType(fn.__code__, {**fn.__globals__, **new},
                                  fn.__name__, fn.__defaults__, fn.__closure__)
    choose = with_globals(core.choose_audit, task_information=information)
    return with_globals(core.plan_channel_policy, choose_audit=choose)


def local_bills(store):
    return np.array([math.fsum(t['price'] for t in store.ledger if t.get('client') == i)
                     for i in range(store.menu.n_clients)])


def affordable_counts(requests, prices, room):
    counts = np.minimum(np.array(requests), np.floor((room + 1e-9) / prices).astype(int))
    if min(counts) < 1 or np.any(counts*prices > room + 1e-8):
        raise ValueError('No affordable local sample')
    return counts.tolist()


def measurements(store):
    # Preserve order, discrete outcomes, repeat identities and price.
    out = []
    for event in store.ledger:
        if event['operation'] == 'gold':
            out.append([event['client'], -1, event['ids'], event['labels'],
                        event['new_ids'], event['price']])
        elif event['operation'] == 'tool':
            out.append([event['client'], event['source'], event['ids'], event['outcomes'],
                        event['repeats'], event['price']])
        elif event['operation'] != 'retain_terminal_gold':
            raise ValueError(event['operation'])
    return out


def adaptive(store, p, cache, cfg, seed, planner):
    """Plan first. Evaluate pooled and local gates on separate copies of paid state."""
    menu = store.menu
    C = menu.coarse
    cap = cfg['cumulative_cap_fractions'][0]
    limits = cap * np.array([len(x) for x in store.X_by_client]) * menu.gold_prices
    plans, delta, audits, _, _ = planner(store, p, C, cache, 'shared', EPS, cfg, seed)
    spent = local_bills(store)
    if np.any(spent > limits * cfg['audit_share'] + 1e-8):
        raise ValueError('Audit cap')
    if any(row['kind'] != 'single' for row in plans):
        raise ValueError('Unexpected production design')
    prices = np.array([menu.gold_prices[i] if r['source'] < 0 else menu.prices[i,r['source']]
                       for i, r in enumerate(plans)])
    original = [row['n'] for row in plans]
    if not np.allclose(prices * original, [r['cost'] for r in plans], rtol=0, atol=1e-8):
        raise ValueError('Production quote mismatch')
    radius = sum(r['bias'] for r in plans) + math.sqrt(sum(r['variance'] for r in plans) / delta)
    if radius > EPS + 1e-10:
        raise ValueError('Requested radius unavailable')
    local = affordable_counts(original, prices, limits-spent)
    pooled_ok = bool((spent + prices*original).sum() <= limits.sum() + 1e-8)
    local_ok = original == local

    def execute(counts, by_client):
        # Branch before any production draw. Both arms pay all their own audits.
        if counts is None:
            return dict(estimate=None, costs=spent.tolist(), production=[])
        quote = spent + prices*counts
        if quote.sum() > limits.sum() + 1e-8 or (by_client and np.any(quote > limits + 1e-8)):
            raise ValueError('Blocked by pre-purchase gate')
        branch = copy.deepcopy(store)
        block = [dict(row, n=n) for row, n in zip(plans, counts, strict=True)]
        est, _ = core.acquire_plan(branch, p, C, block, seed)
        bills = local_bills(branch)
        if not np.allclose(bills, quote, rtol=0, atol=1e-7):
            raise ValueError('Production charges')
        return dict(estimate=float(est[0,0]), costs=bills.tolist(),
                    production=measurements(branch)[len(store.ledger):])

    # An identical committed block at both gates is deterministic. Replay it once.
    capped = execute(local, True)
    pooled = capped if local_ok else execute(original if pooled_ok else None, False)
    return dict(radius=radius, local_return=local_ok, pooled_return=pooled_ok,
                audits=measurements(store), n_audits=len(audits), audit_costs=spent.tolist(),
                plans=[{k:row[k] for k in ('source','nominal','n','support')} for row in plans],
                local_n=local, pooled=pooled, capped=capped)


def dictionary_control(store, p, cap, seed):
    """A scalar-only control with access to the dictionary and repeat draws."""
    menu = store.menu
    rates = np.array(menu.manifest['family_uniform_replacement_probabilities'])
    if menu.coarse.shape[0] != 4 or np.any((rates <= 0) | (rates >= 1)):
        raise ValueError('Unexpected family dictionary')
    pilot_rates, estimates = [], []
    for i, x in enumerate(store.X_by_client):
        budget = cap*len(x)*menu.gold_prices[i]
        pilot = np.random.default_rng([seed,i,762511]).permutation(len(x))[:PILOT]
        unit = menu.prices[i,0]
        quote = PILOT*(menu.gold_prices[i] + unit)
        if quote > budget + 1e-8:
            raise ValueError('Unaffordable pilot')
        y = store.gold(i,pilot,phase='pilot')
        reply = store.tools(i,pilot,0,phase='pilot').outcomes
        hit = menu.coarse[reply,y].sum()
        score = hit*np.log(1.-.75*rates) + (PILOT-hit)*np.log(.25*rates)
        rate = float(rates[np.argmax(score)])
        pilot_rates.append(rate)
        exact = (x[pilot,0] * menu.coarse[0,y]).sum()
        remaining = store.remaining(i)
        n = int(math.floor((budget - quote + 1e-9)/unit))
        if n < 1 or quote+n*unit > budget+1e-8:
            raise ValueError('Blocked deployment')
        rng = np.random.default_rng([seed,i,731221199])
        total = 0.
        # Independent random order on each pass. Truncate only the last pass.
        for start in range(0,n,len(remaining)):
            ids = rng.permutation(remaining)[:n-start]
            raw = store.tools(i,ids,0,phase='deployment').outcomes
            total += (x[ids,0] * ((raw == 0) - .25*rate)/(1.-rate)).sum()
        estimates.append(float((exact + len(remaining)*total/n) / len(x)))
    return dict(estimate=float(p @ estimates), rates=pilot_rates,
                costs=local_bills(store).tolist(), receipts=measurements(store))


def world(seed, cfg):
    X,p,menu,labels,h,meta = core.make_world(seed,cfg)
    cache = core.CorrectionCache(menu,menu.coarse)
    planner = make_planner()
    out = []
    def new_store():
        return core.PaidEvidenceStore(menu, X, labels, h[0], seed=seed)
    for cap in CAPS:
        settings = dict(cfg, cumulative_cap_fractions=[cap, cfg['cumulative_cap_fractions'][1]])
        a = adaptive(new_store(), p, cache, settings, seed + 1000, planner)
        d = dictionary_control(new_store(), p, cap, seed)
        out.append(dict(cap=cap, adaptive=a, dictionary=d))
    # Open the evaluator only after both caps and all estimates are fixed.
    truth = sum(p[i]/len(x)*menu.coarse[:,labels[i]]@x for i,x in enumerate(X))
    return dict(seed=seed, feature_hash=meta['feature_hash'], menu_sha256=menu.sha256,
                target_hash=core.array_hash(truth), truth=float(truth[0,0]),
                census=meta['gold_census_tariff'], gold_prices=menu.gold_prices.tolist(),
                arms=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    path = parser.parse_args().output
    threadpool_limits(limits=1)
    cfg = protocol()
    if json.loads(LOCK.read_bytes()) != cfg:
        raise ValueError('Original sources or environment differ from the archived study')
    path.mkdir(exist_ok=False, parents=True)
    t0 = time.process_time()
    for seed in cfg['confirmation_seeds']:
        raw = encoded(world(seed,cfg))
        file = path / f'{seed}.json.xz'
        with lzma.open(file, 'xb', preset=1) as f:
            f.write(raw)
        print(seed, round(time.process_time()-t0,2), hashlib.sha256(raw).hexdigest(), flush=True)
