"""Charged noisy evidence and a public finite reliability dictionary.

Separate development protocol: family reporting plus three full semantic reports
share an unknown within-family permutation. This replaces, and does not relabel,
the earlier deterministic and known-kernel targeted-protocol panels.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import permutations
import hashlib
import json
import time
from typing import Sequence
import numpy as np


def readonly(x):
    a = np.asarray(x).copy(); a.setflags(write=False); return a


@dataclass(frozen=True)
class StochasticMenu:
    kernels: tuple
    prices: np.ndarray
    gold_prices: np.ndarray
    coarse: np.ndarray
    source_names: tuple
    manifest: dict
    sha256: str

    @property
    def n_clients(self): return len(self.kernels)
    @property
    def n_hypotheses(self): return len(self.kernels[0])
    @property
    def n_sources(self): return len(self.kernels[0][0])
    @property
    def K(self): return self.coarse.shape[1]


def build_shared_permutation_menu(n_clients=8, K=12, groups=4,
        price_multipliers=None, uniform_noise=(.10, .35, .15, .04), noise_profiles=None):
    """Six complete tuples by default; noise is uniform replacement, not error rate."""
    if K % groups or K // groups > 4 or min(n_clients, K, groups) < 1:
        raise ValueError('Require positive dimensions and at most four labels/family')
    width = K // groups
    noise = np.asarray(uniform_noise, float)
    if noise.shape != (4,) or np.any(noise <= 0) or np.any(noise >= 1):
        raise ValueError('Four strictly positive uniform-noise rates below one required')
    multipliers = np.ones(n_clients) if price_multipliers is None else np.asarray(price_multipliers, float)
    if multipliers.shape != (n_clients,) or np.any(multipliers <= 0) or not np.isfinite(multipliers).all():
        raise ValueError('Invalid client price multipliers')
    C = np.zeros((groups, K)); C[np.arange(K)//width, np.arange(K)] = 1
    profiles = [noise] if noise_profiles is None else [np.asarray(v, float) for v in noise_profiles]
    profiles = [np.r_[noise[0], v] if v.shape == (3,) else v for v in profiles]
    if (not profiles or any(v.shape != (4,) or not np.isfinite(v).all() or np.any(v <= 0) or np.any(v >= 1) or v[0] != noise[0] for v in profiles)):
        raise ValueError('Noise profiles need three fine-source rates or four rates with a common declared family rate')
    tuples = []
    permutation_list = list(permutations(range(width)))
    for profile in profiles:
        for perm in permutation_list:
            mapping = np.arange(K)//width*width + np.asarray(perm)[np.arange(K)%width]
            P = np.eye(K)[:, mapping]
            sources = [(1-profile[0])*C + profile[0]/groups]
            sources += [(1-profile[a])*P + profile[a]/K for a in range(1, 4)]
            tuples.append(tuple(readonly(q) for q in sources))
    if len(tuples) > 64: raise ValueError('This development dictionary is limited to64 complete tuples')
    kernels = tuple(tuple(tuples) for _ in range(n_clients))
    prices = readonly(multipliers[:, None] * np.array([1., 4., 12., 24.]))
    gold = readonly(multipliers * 40.)
    manifest = {'protocol_revision': 'noisy_family_and_shared_permutation_full_reports',
                'K': K, 'groups': groups, 'n_clients': n_clients,
                'n_hypotheses': len(tuples), 'uniform_replacement_probabilities': noise.tolist(),
                'permutations': [list(v) for v in permutation_list],
                'noise_profiles': [v.tolist() for v in profiles],
                'hypothesis_order': 'noise_profile_outer_permutation_inner',
                'prices': prices.tolist(), 'gold_prices': gold.tolist(),
                'known_noise_rates_unknown_shared_permutation': len(profiles)==1,
                'unknown_shared_noise_profile': len(profiles)>1,
                'weak_indices_zero_based_gold_separate': True,
                'conditional_fresh_tool_noise': 'independent categorical draws represented by indexed pseudorandom potentials',
                'potential_key': 'seed/client/case/source/epoch/per-case-source-repeat',
                'dictionary_membership_required_for_confidence': True}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return StochasticMenu(kernels, prices, gold, readonly(C),
                          ('family', 'full_cheap', 'full_medium', 'full_deep'), manifest, digest)


@dataclass(frozen=True)
class ToolBatch:
    outcomes: np.ndarray
    call_ids: tuple
    price: float


@dataclass(frozen=True)
class AuditReceipt:
    client: int
    case: int
    source: int
    label: int
    outcome: int
    call_id: int
    store_id: str
    epoch: int
    fresh: bool
    predictable: bool
    new_gold: bool
    gold_price: float
    tool_price: float
    menu_sha256: str


class PaidEvidenceStore:
    """Private backend. Controllers receive known labels, public X, and receipts.

    tools() ALWAYS buys fresh independent outcomes, including on a repeated case.
    cached(call_id) reuses an existing record and can never create an audit receipt.
    Pending terminal gold becomes retained only after the frozen estimator is formed.
    """
    def __init__(self, menu, X_by_client, labels_by_client, true_hypotheses,
                 *, seed, epoch=0):
        c0, w0 = time.process_time(), time.perf_counter()
        self.menu = menu
        self.X_by_client = tuple(readonly(np.asarray(x, float)) for x in X_by_client)
        self._labels = tuple(readonly(np.asarray(y, int)) for y in labels_by_client)
        self._hypotheses = np.asarray(true_hypotheses, int).copy()
        if len(self.X_by_client) != menu.n_clients or len(self._labels) != menu.n_clients:
            raise ValueError('Client count mismatch')
        if self._hypotheses.shape != (menu.n_clients,) or np.any(self._hypotheses < 0) or np.any(self._hypotheses >= menu.n_hypotheses):
            raise ValueError('Hidden tuple outside dictionary')
        for X, y in zip(self.X_by_client, self._labels):
            if X.ndim != 2 or len(X) != len(y) or not len(y) or not np.isfinite(X).all() or np.any(y < 0) or np.any(y >= menu.K):
                raise ValueError('Invalid fixed pool')
        self.seed = int(seed); self.epoch = int(epoch)
        self.store_id = hashlib.sha256(f'{menu.sha256}/{seed}/{epoch}'.encode()).hexdigest()[:24]
        self._repeat = [[np.zeros(len(self.X_by_client[i]), dtype=np.uint64)
                         for _a in range(menu.n_sources)] for i in range(menu.n_clients)]
        self._potential_keys = {}
        self._known = [dict() for _ in range(menu.n_clients)]
        self._pending = [dict() for _ in range(menu.n_clients)]
        self._cache = {}; self._next_call = 0
        self.ledger = []; self.commits = []
        self._query_cpu = self._query_wall = 0.; self._bytes = 0
        self.build_cpu_seconds = time.process_time()-c0
        self.build_wall_seconds = time.perf_counter()-w0

    def _ids(self, client, ids):
        i = int(client); raw = np.asarray(ids)
        if i < 0 or i >= self.menu.n_clients or raw.ndim != 1 or not np.all(raw == raw.astype(int)):
            raise ValueError('Invalid client/indices')
        out = raw.astype(int)
        if len(set(out.tolist())) != len(out) or np.any(out < 0) or np.any(out >= len(self.X_by_client[i])):
            raise ValueError('One distinct valid case per batch required')
        return i, out

    def known(self, client): return dict(self._known[int(client)])
    def remaining(self, client):
        i = int(client)
        return np.asarray([j for j in range(len(self.X_by_client[i])) if j not in self._known[i]], int)
    @property
    def total_cost(self): return float(sum(row['price'] for row in self.ledger))

    def _record(self, row, cpu, wall):
        payload = json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        row['serialized_bytes'] = len(payload)
        row['cpu_seconds'] = time.process_time()-cpu
        row['wall_seconds'] = time.perf_counter()-wall
        self._bytes += len(payload); self._query_cpu += row['cpu_seconds']; self._query_wall += row['wall_seconds']
        self.ledger.append(row)

    def gold(self, client, ids, *, phase='calibration', retain=True):
        c0, w0 = time.process_time(), time.perf_counter()
        i, ids = self._ids(client, ids)
        if any(j in self._pending[i] for j in ids):
            raise ValueError('Pending terminal labels cannot be repurchased before commit')
        new = [int(j) for j in ids if int(j) not in self._known[i]]
        result = np.empty(len(ids), int)
        for r, j in enumerate(ids):
            j = int(j)
            if j in self._known[i]: result[r] = self._known[i][j]
            else:
                result[r] = self._labels[i][j]
                (self._known if retain else self._pending)[i][j] = int(result[r])
        self._record({'operation': 'gold', 'phase': phase, 'client': i, 'ids': ids.tolist(),
                      'labels': result.tolist(), 'new_ids': new, 'retain_immediately': bool(retain),
                      'epoch': self.epoch, 'price': float(len(new)*self.menu.gold_prices[i])}, c0, w0)
        return result

    def retain_pending(self):
        c0, w0 = time.process_time(), time.perf_counter()
        counts = []
        for known, pending in zip(self._known, self._pending):
            if set(known) & set(pending): raise ArithmeticError('Gold retained twice')
            counts.append(len(pending)); known.update(pending); pending.clear()
        self._record({'operation': 'retain_terminal_gold', 'counts': counts, 'price': 0.,
                      'after_frozen_estimator': True, 'epoch': self.epoch}, c0, w0)

    def tools(self, client, ids, source, *, phase='production'):
        c0, w0 = time.process_time(), time.perf_counter()
        i, ids = self._ids(client, ids); a = int(source)
        if a < 0 or a >= self.menu.n_sources: raise ValueError('Invalid source')
        Q = self.menu.kernels[i][self._hypotheses[i]][a]
        y = self._labels[i][ids]
        repeats = self._repeat[i][a][ids].copy()
        key = (i, a, self.epoch)
        if key not in self._potential_keys:
            self._potential_keys[key] = np.random.SeedSequence([self.seed, i, a, self.epoch, 19031]).generate_state(2, dtype=np.uint64)
        first, second = self._potential_keys[key]
        def mix64(values):
            with np.errstate(over='ignore'):
                z = np.asarray(values, np.uint64) + np.uint64(0x9E3779B97F4A7C15)
                z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
                z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
                return z ^ (z >> np.uint64(31))
        with np.errstate(over='ignore'):
            random_bits = mix64(mix64(ids.astype(np.uint64)+first) ^ mix64(repeats+second))
        U = (random_bits >> np.uint64(11)).astype(float) * (1./9007199254740992.)
        self._repeat[i][a][ids] += 1
        out = np.minimum((U[None, :] > np.cumsum(Q[:, y], axis=0)).sum(axis=0), len(Q)-1).astype(int)
        calls = tuple(range(self._next_call, self._next_call+len(ids))); self._next_call += len(ids)
        for j, u, call in zip(ids, out, calls):
            self._cache[call] = {'client': i, 'case': int(j), 'source': a, 'outcome': int(u),
                                 'epoch': self.epoch, 'call_id': call}
        for call, repeat in zip(calls, repeats): self._cache[call]['repeat'] = int(repeat)
        price = float(len(ids)*self.menu.prices[i, a])
        self._record({'operation': 'tool', 'phase': phase, 'client': i, 'source': a,
                      'ids': ids.tolist(), 'outcomes': out.tolist(), 'call_ids': list(calls),
                      'repeats': repeats.astype(int).tolist(),
                      'fresh_count': len(ids), 'epoch': self.epoch, 'price': price,
                      'cached_outputs_counted_as_fresh': False}, c0, w0)
        return ToolBatch(readonly(out), calls, price)

    def cached(self, call_id):
        c0, w0 = time.process_time(), time.perf_counter()
        value = dict(self._cache[int(call_id)])
        self._record({'operation': 'cached_tool_reuse', **value, 'price': 0., 'fresh_count': 0}, c0, w0)
        return value

    def audit(self, client, case, source):
        return self.audit_many(client, [case], source)[0]

    def audit_many(self, client, ids, source):
        i, ids = self._ids(client, ids); a = int(source)
        if a < 0 or a >= self.menu.n_sources: raise ValueError('Invalid audit source')
        # Both the cases and the source are committed before any current outcome.
        self.commits.append({'client': i, 'ids': ids.tolist(), 'source': a,
                             'before_ledger_index': len(self.ledger), 'epoch': self.epoch})
        new = [int(j) not in self._known[i] for j in ids]
        labels = self.gold(i, ids, phase='audit', retain=True)
        batch = self.tools(i, ids, a, phase='audit')
        return tuple(AuditReceipt(i, int(j), a, int(k), int(u), call, self.store_id,
                                   self.epoch, True, True, bool(is_new),
                                   float(self.menu.gold_prices[i]) if is_new else 0.,
                                   float(self.menu.prices[i, a]), self.menu.sha256)
                     for j, k, u, call, is_new in zip(ids, labels, batch.outcomes, batch.call_ids, new))

    def advance_epoch(self, true_hypotheses, *, epoch):
        """Backend-only scheduled change. It does not renew an old certificate."""
        h = np.asarray(true_hypotheses, int)
        if h.shape != self._hypotheses.shape or np.any(h < 0) or np.any(h >= self.menu.n_hypotheses) or int(epoch) <= self.epoch:
            raise ValueError('Invalid scheduled epoch')
        self._hypotheses = h.copy(); self.epoch = int(epoch)
        for client in self._repeat:
            for counts in client: counts.fill(0)

    def resources(self):
        return {'total_cost': self.total_cost,
                'gold_cost': float(sum(r['price'] for r in self.ledger if r['operation']=='gold')),
                'tool_cost': float(sum(r['price'] for r in self.ledger if r['operation']=='tool')),
                'fresh_tool_calls': sum(r.get('fresh_count', 0) for r in self.ledger),
                'new_gold_labels': sum(len(r.get('new_ids', [])) for r in self.ledger),
                'query_cpu_seconds': self._query_cpu, 'query_wall_seconds': self._query_wall,
                'serialized_bytes': self._bytes, 'build_cpu_seconds': self.build_cpu_seconds,
                'build_wall_seconds': self.build_wall_seconds}
