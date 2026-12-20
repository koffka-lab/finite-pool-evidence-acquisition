"""Exact reuse of deterministic operations within the synthetic run only.

Audit observations are cached inside a single simulated world's backend.
Every fresh ledger still starts empty. Only completing a paid action returns
its indexed outcome. Use run.py --direct to disable both caches below.
"""
from functools import lru_cache
from matrix import core, np, math
from stochastic_evidence import AuditReceipt


class Store(core.PaidEvidenceStore):
    def __init__(self, *args, responses, **kwargs):
        super().__init__(*args, **kwargs)
        self._responses = responses

    def audit(self, i, j, a):
        # Only scalar calibration calls use this cache. Production calls
        # (including every SRS draw) run through the original provider.
        new = j not in self._known[i]
        repeat = int(self._repeat[i][a][j])
        key = self.store_id, i, j, a, repeat, new
        if key not in self._responses:
            receipt = super().audit(i, j, a)
            self._responses[key] = receipt, self.ledger[-2], self.ledger[-1]
            return receipt
        previous, gold, weak = self._responses[key]
        call = self._next_call
        self.commits.append(dict(client=i, ids=[j], source=a, before_ledger_index=len(self.ledger),
                                 epoch=self.epoch))
        self._known[i][j] = previous.label
        self._repeat[i][a][j] += 1
        self._next_call += 1
        self._cache[call] = dict(client=i, case=j, source=a, outcome=previous.outcome,
                                 epoch=self.epoch, call_id=call, repeat=repeat)
        payload = weak['serialized_bytes'] + len(str(call)) - len(str(previous.call_id))
        self._bytes += gold['serialized_bytes'] + payload
        self.ledger.extend([dict(gold, cpu_seconds=0., wall_seconds=0.),
                            dict(weak, call_ids=[call], serialized_bytes=payload,
                                 cpu_seconds=0., wall_seconds=0.)])
        return AuditReceipt(i, j, a, previous.label, previous.outcome, call,
                            self.store_id, self.epoch, True, True, new,
                            previous.gold_price, previous.tool_price, self.menu.sha256)


@lru_cache(maxsize=65536)
def normalize(raw):
    logmass = np.frombuffer(raw, dtype=np.float64)
    v = core.logsumexp(logmass)
    return v, np.exp(logmass - v)


class Calibration(core.FiniteCalibration):
    """Original likelihood-ratio recursion with equal uniform priors."""
    def __init__(self, menu, *, delta_Q, max_epochs, epoch):
        super().__init__(menu, delta_Q=delta_Q, max_epochs=max_epochs, epoch=epoch)
        self._logprior = np.log(self._mixture[0])
        self._threshold = math.log(1 / self.delta_client_epoch)
        self._support = [tuple(range(menu.n_hypotheses))] * menu.n_clients
        self._probs = [normalize(self._logprior.tobytes())[1]] * menu.n_clients
        self._logs = {}

    def update(self, r):
        key = (r.store_id, r.epoch, r.call_id)
        if (not isinstance(r, AuditReceipt) or not r.fresh or not r.predictable or
                r.menu_sha256 != self.menu.sha256 or r.epoch != self.epoch or key in self._seen):
            raise ValueError('Invalid calibration receipt')
        self._seen.add(key)
        i, a, y, z = r.client, r.source, r.label, r.outcome
        k = i, a, y, z
        if k not in self._logs:
            self._logs[k] = np.log([q[a][z, y] for q in self.menu.kernels[i]])
        self.log_likelihood[i] += self._logs[k]
        v = self.log_likelihood[i]
        mixture, self._probs[i] = normalize((self._logprior+v).tobytes())
        self.max_log_e[i] = np.maximum(self.max_log_e[i], mixture-v)
        self._support[i] = tuple(np.flatnonzero(self.max_log_e[i] < self._threshold).tolist())
        self.audit_counts[i, a, y] += 1
        return self._support[i]

    def confidence(self, i):
        return self._support[i]

    def posterior(self, i):
        return self._probs[i]
