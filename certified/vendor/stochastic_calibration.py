"""Time-uniform finite-dictionary reliability confidence from paid fresh audits.

For candidate h, E_t(h)=sum_l w_l L_t(l)/L_t(h), with FIXED positive w.
Under true h, each likelihood ratio is a nonnegative martingale for predictable
fresh source calls conditional on the revealed fine class. Ville's inequality
gives P_h(sup_t E_t(h)>=1/delta_i)<=delta_i. A union over clients and declared
stationary epochs spends delta_Q, not delta_Q multiplied by the number of h.
The planning posterior has a separate prior and never filters confidence.
"""
from __future__ import annotations
import math
import time
import numpy as np
from scipy.special import logsumexp
from stochastic_evidence import AuditReceipt


class FiniteCalibration:
    def __init__(self, menu, *, delta_Q=.01, max_epochs=1, epoch=0,
                 planning_prior=None, confidence_mixture_prior=None):
        c0, w0 = time.process_time(), time.perf_counter()
        if not 0 < delta_Q < 1 or int(max_epochs) != max_epochs or max_epochs < 1 or not 0 <= epoch < max_epochs:
            raise ValueError('Invalid predeclared confidence spending')
        self.menu = menu; self.delta_Q = float(delta_Q)
        self.max_epochs = int(max_epochs); self.epoch = int(epoch)
        self.delta_client_epoch = self.delta_Q/(menu.n_clients*self.max_epochs)
        shape = (menu.n_clients, menu.n_hypotheses)
        self._planning_prior = np.full(shape, 1/menu.n_hypotheses) if planning_prior is None else np.asarray(planning_prior, float).copy()
        self._mixture = np.full(shape, 1/menu.n_hypotheses) if confidence_mixture_prior is None else np.asarray(confidence_mixture_prior, float).copy()
        for prior, positive in ((self._planning_prior, False), (self._mixture, True)):
            if prior.shape != shape or not np.isfinite(prior).all() or np.any(prior < 0) or (positive and np.any(prior <= 0)) or not np.allclose(prior.sum(axis=1),1,atol=1e-12,rtol=0):
                raise ValueError('Invalid separate planning/confidence prior')
            prior.setflags(write=False)
        self.log_likelihood = np.zeros(shape)
        self.max_log_e = np.zeros(shape)
        self.audit_counts = np.zeros((menu.n_clients, menu.n_sources, menu.K), int)
        self._seen = set(); self.model_diagnostic = np.zeros(menu.n_clients, bool)
        self.history = []
        self.cpu_seconds = time.process_time()-c0; self.wall_seconds = time.perf_counter()-w0

    def update(self, receipt):
        c0, w0 = time.process_time(), time.perf_counter()
        if not isinstance(receipt, AuditReceipt) or not receipt.fresh or not receipt.predictable:
            raise ValueError('Only a predictably committed fresh paid audit can update confidence')
        if receipt.menu_sha256 != self.menu.sha256 or receipt.epoch != self.epoch:
            raise ValueError('Receipt belongs to a different dictionary or stationary epoch')
        key = (receipt.store_id, receipt.epoch, receipt.call_id)
        if key in self._seen: raise ValueError('A cached/replayed record cannot tighten confidence')
        i, a, k, u = receipt.client, receipt.source, receipt.label, receipt.outcome
        if not 0 <= i < self.menu.n_clients or not 0 <= a < self.menu.n_sources or not 0 <= k < self.menu.K:
            raise ValueError('Invalid audit receipt')
        probabilities = np.array([q[a][u, k] if 0 <= u < len(q[a]) else 0.
                                  for q in self.menu.kernels[i]])
        with np.errstate(divide='ignore'):
            self.log_likelihood[i] += np.log(probabilities)
            mixture = logsumexp(np.log(self._mixture[i]) + self.log_likelihood[i])
        if not np.isfinite(mixture):
            self.model_diagnostic[i] = True
            current = np.full(self.menu.n_hypotheses, np.inf)
        else:
            current = mixture-self.log_likelihood[i]
        self.max_log_e[i] = np.maximum(self.max_log_e[i], current)
        self.audit_counts[i, a, k] += 1; self._seen.add(key)
        self.history.append({'client': i, 'case': receipt.case, 'source': a, 'label': k,
                             'outcome': u, 'call_id': receipt.call_id, 'store_id': receipt.store_id,
                             'epoch': receipt.epoch, 'new_gold': receipt.new_gold,
                             'incremental_price': receipt.gold_price+receipt.tool_price,
                             'survivors': list(self.confidence(i))})
        self.cpu_seconds += time.process_time()-c0; self.wall_seconds += time.perf_counter()-w0
        return self.confidence(i)

    def confidence(self, client):
        return tuple(np.flatnonzero(self.max_log_e[int(client)] < math.log(1/self.delta_client_epoch)).tolist())

    def posterior(self, client):
        i = int(client)
        with np.errstate(divide='ignore'):
            logmass = np.log(self._planning_prior[i]) + self.log_likelihood[i]
        normalizer = logsumexp(logmass)
        if not np.isfinite(normalizer):
            # Diagnostic planning fallback has NO effect on confidence or a certificate.
            return self._planning_prior[i].copy()
        return np.exp(logmass-normalizer)

    def expected_information(self, client, known_label, source):
        """Planning-only expected channel entropy reduction for a known anchor."""
        i, k, a = int(client), int(known_label), int(source)
        if not 0 <= k < self.menu.K or not 0 <= a < self.menu.n_sources:
            raise ValueError('Invalid public/paid anchor information')
        prior = self.posterior(i)
        likelihood = np.stack([q[a][:, k] for q in self.menu.kernels[i]])
        joint = prior[:, None]*likelihood; mass = joint.sum(axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.divide(likelihood, mass[None, :], out=np.ones_like(likelihood), where=mass[None, :]>0)
            terms = np.where(joint>0, joint*np.log(ratio), 0.)
        return max(0., float(terms.sum()))

    def record(self):
        def finite_list(a):
            return [[float(v) if np.isfinite(v) else None for v in row] for row in a]
        return {'menu_sha256': self.menu.sha256, 'epoch': self.epoch,
                'delta_Q': self.delta_Q, 'max_epochs': self.max_epochs,
                'delta_client_epoch': self.delta_client_epoch,
                'confidence_rule': 'running_max_fixed_mixture_likelihood_ratio_e_process',
                'threshold': 1/self.delta_client_epoch,
                'survivors': [list(self.confidence(i)) for i in range(self.menu.n_clients)],
                'log_likelihood': finite_list(self.log_likelihood),
                'max_log_e': finite_list(self.max_log_e),
                'planning_posterior': [self.posterior(i).tolist() for i in range(self.menu.n_clients)],
                'confidence_mixture_prior': self._mixture.tolist(),
                'planning_prior': self._planning_prior.tolist(),
                'audit_counts': self.audit_counts.tolist(),
                'fresh_audits': len(self._seen), 'history': list(self.history),
                'model_diagnostic': self.model_diagnostic.tolist(),
                'cpu_seconds': self.cpu_seconds, 'wall_seconds': self.wall_seconds,
                'scope': 'stable_true_dictionary_member_each_predeclared_epoch',
                'channel_posterior_is_not_a_confidence_set': True}
