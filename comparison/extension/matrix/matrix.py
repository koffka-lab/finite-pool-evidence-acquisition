"""Shared first-epoch planner for the post hoc full-matrix comparisons.

All planning inputs are public or previously purchased. Replacing the local
terminal solver changes all arms together, including the optimistic lookahead.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import math
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'certified'))
import certified_core as core

ARMS = ('adaptive', 'effecxtive', 'fixed', 'first', 'gold')


def edge_gain(prior, likelihood, groups):
    """Golovin, Krause & Ray (2010), Algorithm 1, on task classes.

    The expected increase in squared posterior mass equals the expected
    squared displacement of the posterior. The latter avoids cancellation.
    """
    joint = np.zeros((max(groups) + 1, likelihood.shape[1]))
    np.add.at(joint, groups, prior[:, None] * likelihood)
    pi, mass = joint.sum(1), joint.sum(0)
    positive = mass > 0
    supported = joint if positive.all() else joint[:, positive]
    movement = supported / mass[positive] - pi[:, None]
    return float((np.square(movement).sum(0) * mass[positive]).sum())


class Scores:
    """Memoize deterministic acquisition scores, never observations.

    A table depends only on the task, menu kernels, posterior and score type.
    Each instance is scoped to a single menu and task. A repeated posterior
    therefore saves arithmetic without sharing a bank or a calibration state.
    """
    def __init__(self, menu, C):
        self.menu, self.C = menu, C
        nperm = len(menu.manifest['permutations'])
        self.groups = np.arange(menu.n_hypotheses)
        if len(C) == 4:  # As in the original coarse/fine task comparison.
            self.groups //= nperm
        # Dictionary constructors in this study share kernels across clients.
        self.keys, self.kernels, self.values = [], {}, {}
        for kernels in menu.kernels:
            key = tuple(id(q) for q in kernels)
            self.keys.append(key)
            if key not in self.kernels:
                self.kernels[key] = [np.stack([q[a].T for q in kernels])
                                     for a in range(menu.n_sources)]

    def table(self, prior, i, edge):
        key = self.keys[i]
        index = (key, prior.tobytes(), edge)
        if index not in self.values:
            self.values[index] = np.asarray([
                self.by_label(prior, src, edge) for src in self.kernels[key]])
        return self.values[index]

    def by_label(self, prior, src, edge):
        # Compute the same label-wise gains as edge_gain/task_information in
        # one array, retaining the original summation order within each label.
        if not np.all(prior > 0) or not np.all(src > 0):
            score = edge_gain if edge else core.task_information
            return [score(prior, like, self.groups) for like in src.transpose(1, 0, 2)]
        joint = np.zeros((max(self.groups) + 1, *src.shape[1:]))
        np.add.at(joint, self.groups, prior[:, None, None] * src)
        joint = joint.transpose(1, 0, 2).copy()
        pi, mass = joint.sum(2), joint.sum(1)
        if edge:
            movement = joint / mass[:, None, :] - pi[:, :, None]
            return (np.square(movement).sum(1) * mass).sum(1)
        denom = pi[:, :, None] * mass[:, None, :]
        terms = joint * np.log(joint / denom)
        return np.maximum(0., terms.reshape(len(joint), -1).sum(1))

    def propose(self, store, cal, i, room, rng, edge):
        """Use the upstream actions, costs, label prior, tie order and cutoff."""
        menu = self.menu
        known = store.known(i)
        anchors = {}
        for j, y in sorted(known.items()):
            anchors.setdefault(y, j)
        counts = np.ones(menu.K)
        for y in known.values():
            counts[y] += 1
        labels = counts / counts.sum()
        N = len(store.X_by_client[i])
        offers = []
        for a, gain in enumerate(self.table(cal.posterior(i), i, edge)):
            price = float(menu.prices[i, a])
            if price <= room + 1e-9:
                for y, j in anchors.items():
                    offers.append((gain[y] / price, gain[y], -price, -a, -j, j, a, 'refresh'))
            price = float(menu.gold_prices[i] + menu.prices[i, a])
            if len(known) < N and price <= room + 1e-9:
                g = float(labels @ gain)
                offers.append((g / price, g, -price, -a, -N, None, a, 'new_anchor'))
        if not offers:
            return None
        winner = max(offers, key=lambda z: z[:5])
        if winner[0] <= 1e-14:
            return None
        j = int(rng.choice(store.remaining(i))) if winner[5] is None else int(winner[5])
        return j, winner[6], winner[7], float(winner[1]), float(-winner[2])


def planner(arm, best_local_plan=core.best_local_plan, scores=None, *,
            gold_option=False, calibration=core.FiniteCalibration):
    """Return a planner with the same call convention as plan_channel_policy."""
    if arm not in ARMS:
        raise ValueError(arm)

    def plan(store, p, C, cache, policy, epsilon, cfg, seed):
        if store.epoch != 0 or store.ledger:
            raise ValueError('A request starts from an empty first-epoch store')
        menu, I = store.menu, store.menu.n_clients
        gains = scores or Scores(menu, C)
        if gains.menu is not menu or not np.array_equal(gains.C, C):
            raise ValueError('Score cache belongs to another menu or task')
        delta = cfg['moment_delta_per_epoch']
        cal = calibration(menu, delta_Q=cfg['channel_delta'], max_epochs=2, epoch=0)
        target = delta * (epsilon - 1e-9)**2 / I
        sources = () if arm == 'gold' else tuple(range(menu.n_sources))
        caps = [cfg['cumulative_cap_fractions'][0] * len(x) * g
                for x, g in zip(store.X_by_client, menu.gold_prices)]
        limit = cfg['audit_cap_per_client_epoch']
        if arm == 'gold':
            limit = 0
        if arm == 'fixed':
            limit = int(cfg['fixed_budgets'][f'{epsilon:.2f}'])
            if not 0 <= limit <= cfg['audit_cap_per_client_epoch']:
                raise ValueError('Invalid fixed budget')
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0, 640221]))
        audits, visits = [], []
        paid = 0.
        # The local bound and tariff depend on the bank and LR support, not
        # the posterior masses or the order in which the bank was acquired.
        memo = {}

        def terminal(i, optimistic=False):
            key = (i, optimistic, cal.confidence(i), tuple(store.known(i).items()))
            if key not in memo:
                memo[key] = best_local_plan(store, p, C, cache, cal, i, target,
                                            sources, optimistic)
            return memo[key]

        local = [terminal(i) for i in range(I)]

        gold_candidates = {}

        def affordable():
            total = paid + sum(r['cost'] for r in local)
            bound = sum(r['bias'] for r in local) + math.sqrt(sum(r['variance'] for r in local) / delta)
            if gold_option:
                # Pure gold depends on the number of previously verified
                # cases, not their responses, the LR support or tool repeats.
                import tight
                key = tuple(len(store.known(i)) for i in range(I))
                if key not in gold_candidates:
                    gold = tight.gold_plan(store, p, C, epsilon, delta)
                    gold_candidates[key] = sum(r['cost'] for r in gold), tight.radius(gold, delta, 'gold')
                cost, radius = gold_candidates[key]
                total, bound = min((total, bound), (paid + cost, radius))
            visits.append((float(total), float(bound)))
            return total <= sum(caps) + 1e-8 and bound <= epsilon + 1e-10

        ready = arm == 'first' and affordable()
        for i in range(I):
            if ready:
                break
            spent = 0.
            for _ in range(limit):
                if arm == 'first' and local[i]['cost'] + spent <= caps[i] + 1e-9:
                    break
                room = cfg['audit_share'] * caps[i] - spent
                action = gains.propose(store, cal, i, room, rng, arm == 'effecxtive')
                if action is None:
                    break
                j, a, kind, gain, price = action
                if arm in ('adaptive', 'effecxtive'):
                    optimistic = terminal(i, True)['cost']
                    if (local[i]['cost'] - optimistic <= price + 1e-9 or
                            optimistic + price > caps[i] - spent + 1e-9):
                        break
                receipt = store.audit(i, j, a)
                cal.update(receipt)
                actual = receipt.gold_price + receipt.tool_price
                if abs(price - actual) > 1e-8:
                    raise ArithmeticError('Quoted and paid audit prices disagree')
                spent += actual
                paid += actual
                audits.append(dict(client=i, case=j, source=a, kind=kind, price=actual,
                                   information=gain))
                if arm != 'fixed':
                    local[i] = terminal(i)
                if arm == 'first' and affordable():
                    ready = True
                    break
            if spent > cfg['audit_share'] * caps[i] + 1e-8:
                raise ArithmeticError('Calibration overspend')
            if arm == 'fixed':
                local[i] = terminal(i)
        if abs(paid - store.total_cost) > 1e-7:
            raise ArithmeticError('Calibration ledger mismatch')
        supports = [[list(cal.confidence(i)) for _ in range(menu.n_sources)] for i in range(I)]
        return local, delta, audits, supports, dict(arm=arm, cost_and_radius_path=visits,
                                                   affordable=bool(ready))

    return plan
