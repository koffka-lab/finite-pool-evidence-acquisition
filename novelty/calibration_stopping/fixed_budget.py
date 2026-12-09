"""Matched fixed calibration budgets; the imported certified executor is unchanged.

The only policy intervention is replacing the adaptive calibration stopping
conditions by a development-selected maximum audit count per client.  All
actions still use the original task-information/price ranking and paid provider.
"""
from __future__ import annotations

from pathlib import Path
import sys
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'certified'))
import certified_core as core


def fixed_calibration_plan(store, p, C, cache, policy, epsilon, cfg, seed):
    if policy != 'shared' or store.epoch != 0:
        raise ValueError('This matched intervention is first-epoch shared calibration only')
    budget = int(cfg['fixed_audit_budget'])
    if budget < 0 or budget > cfg['audit_cap_per_client_epoch']:
        raise ValueError('Fixed audit budget exceeds the common action cap')
    menu, I = store.menu, store.menu.n_clients
    delta_m = cfg['moment_delta_per_epoch']
    target = delta_m * (epsilon - 1e-9) ** 2 / I
    cal = core.FiniteCalibration(menu, delta_Q=cfg['channel_delta'],
                                 max_epochs=2, epoch=store.epoch)
    production = tuple(range(menu.n_sources))
    audit_rows, stops = [], []
    all_cost = np.array([sum(r['price'] for r in store.ledger
                             if r.get('client') == i) for i in range(I)])
    caps = np.array([cfg['cumulative_cap_fractions'][store.epoch] * len(x) * g
                     for x, g in zip(store.X_by_client, menu.gold_prices)])
    rng = np.random.default_rng(np.random.SeedSequence([seed, store.epoch, 640221]))
    for i in range(I):
        start = all_cost[i]
        audit_room = cfg['audit_share'] * max(0., caps[i] - start)
        count, reason = 0, 'fixed_count_budget'
        for _ in range(budget):
            room = min(caps[i] - all_cost[i], audit_room - (all_cost[i] - start))
            proposal = core.choose_audit(store, cal, i, room, rng, C,
                                         tuple(range(menu.n_sources)))
            if proposal is None:
                reason = 'no_affordable_positive_information_action'
                break
            j, a, kind, gain, price = proposal
            receipt = store.audit(i, j, a)
            cal.update(receipt)
            actual = receipt.gold_price + receipt.tool_price
            if abs(price - actual) > 1e-8:
                raise ArithmeticError('Quoted and actual audit tariff differ')
            all_cost[i] += actual
            count += 1
            audit_rows.append({'client': i, 'case': j, 'source': a, 'kind': kind,
                               'price': actual, 'information': gain,
                               'survivors': list(map(int, core.supports(cal, i, a)))})
        if count > cfg['audit_cap_per_client_epoch'] or all_cost[i] - start > audit_room + 1e-8:
            raise ArithmeticError('Common per-client calibration cap violated')
        stops.append({'client': i, 'audits': count, 'reason': reason,
                      'paid_calibration_tariff': float(all_cost[i] - start),
                      'calibration_tariff_cap': float(audit_room)})
    local = [core.best_local_plan(store, p, C, cache, cal, i, target, production)
             for i in range(I)]
    sups = [[list(map(int, core.supports(cal, i, a))) for a in production]
            for i in range(I)]
    return local, delta_m, audit_rows, sups, {
        'planner': 'equal-client-variance minimum-tariff single-source library',
        'stopping': 'fixed audit-count budget, common tariff cap and no-information termination',
        'fixed_audit_budget': budget, 'client_stops': stops,
    }


# Use the exact upstream executor bytecode with one locally bound planner.
# No monkey patch mutates the upstream module or affects the adaptive arm.
_fixed_executor = types.FunctionType(
    core.execute_policy.__code__,
    {**core.execute_policy.__globals__, 'plan_channel_policy': fixed_calibration_plan},
    name='execute_fixed_budget', argdefs=core.execute_policy.__defaults__,
    closure=core.execute_policy.__closure__,
)


def execute_fixed(store, p, C, cache, epsilon, cfg, seed, budget):
    fixed_cfg = {**cfg, 'fixed_audit_budget': int(budget)}
    return _fixed_executor(store, p, C, cache, 'shared', epsilon, fixed_cfg, seed, None)


def execute_adaptive(store, p, C, cache, epsilon, cfg, seed):
    return core.execute_policy(store, p, C, cache, 'shared', epsilon, cfg, seed, None)
