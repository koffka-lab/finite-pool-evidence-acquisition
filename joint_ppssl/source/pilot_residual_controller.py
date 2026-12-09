"""Development-only paired-residual planning with a paid split pilot.

The target remains the original weighted finite-population task. The pilot
head and held-out pilot covariance are planning surrogates. Neither their
posterior average nor the local score is a statistical gradient certificate.
The unchanged moment module separately certifies the acquired label moment.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from federated_learning import probabilities
from stochastic_calibration import FiniteCalibration
from stochastic_moments import (
    make_correction_bank, gold_correction, freeze_moment_plan, acquire_moment,
)
from family_quotient_controller import (
    SeparateCalibration, confidence_for, posterior_for, choose_audit,
)
from task_quotient_information import build_task_quotient


def fit_pilot_head(store, C, p, train_ids, rounds):
    """An auxiliary head fitted only to its paid training half."""
    c0, w0 = time.process_time(), time.perf_counter()
    X, weights, targets = [], [], []
    for i, ids in enumerate(train_ids):
        ids = np.asarray(ids, int)
        known = store.known(i)
        if len(ids) < 2 or any(int(j) not in known for j in ids):
            raise ValueError("The auxiliary head needs a paid training half")
        X.append(store.X_by_client[i][ids])
        weights.append(np.full(len(ids), p[i] / len(ids)))
        targets.append(C[:, [known[int(j)] for j in ids]].T)
    x, weight, target = np.concatenate(X), np.concatenate(weights), np.concatenate(targets)
    gram = x.T @ (weight[:, None] * x)
    L = float(.5 * np.linalg.eigvalsh(gram)[-1])
    if not np.isfinite(L) or L <= 0:
        raise ValueError("Positive pilot curvature required")
    moment = (target * weight[:, None]).T @ x
    W = np.zeros_like(moment)
    for _ in range(int(rounds)):
        W -= ((probabilities(W, x) * weight[:, None]).T @ x - moment) / L
    I, r, d = len(p), *W.shape
    record = {
        "W": W.tolist(), "training_ids_by_client": [list(map(int, ids)) for ids in train_ids],
        "rounds": int(rounds), "sample_L": L, "step": 1 / L,
        "sample_gram": gram.tolist(), "initialization": "zero",
        "logical_training_bytes": int((rounds * (I + 1) + I) * r * d * 8),
        "logical_curvature_setup_bytes": int((I * d * d + I) * 8),
        "cpu_seconds": time.process_time() - c0, "wall_seconds": time.perf_counter() - w0,
        "role": "Auxiliary planning head only; final predictor restarts from zero",
    }
    return W, record


def residual_trace_components(X, labels, prediction, C, D, kernels):
    """Conditional traces for each public hypothesis, using held-out paid labels.

    Between uses the unbiased (m-1) divisor. Hence production variance uses
    (1/n - 1/M)*between, not an additional population-FPC division by n.
    """
    X, labels, prediction = np.asarray(X, float), np.asarray(labels, int), np.asarray(prediction, float)
    m = len(X)
    if m < 2 or len(labels) != m or prediction.shape != (m, len(C)):
        raise ValueError("At least two matching held-out paid cases required")
    Q = np.asarray(kernels, float)
    means = np.einsum("ru,huk->hrk", D, Q, optimize=True)
    targets = means[:, :, labels].transpose(0, 2, 1)
    residual = prediction[None, :, :] - targets
    x2 = np.sum(X * X, axis=1)
    squared = np.sum(residual * residual, axis=2) * x2[None, :]
    average = np.matmul(residual.transpose(0, 2, 1), X) / m
    between = (squared.sum(axis=1) - m * np.sum(average * average, axis=(1, 2))) / (m - 1)
    outcome_second = np.einsum("u,huk->hk", np.sum(D * D, axis=0), Q, optimize=True)
    conditional_noise = outcome_second[:, labels] - np.sum(targets * targets, axis=2)
    within = np.mean(conditional_noise * x2[None, :], axis=1)
    beta = np.max(np.linalg.norm(means - C[None, :, :], axis=1), axis=1)
    if min(float(between.min()), float(within.min())) < -1e-10:
        raise ArithmeticError("Negative residual variance beyond roundoff")
    return np.maximum(between, 0.), np.maximum(within, 0.), beta


@dataclass
class ResidualWorkspace:
    menu: object
    C: np.ndarray
    p: np.ndarray
    bank: tuple
    statistics: tuple
    allowed_production_sources: tuple
    feature_bounds: np.ndarray
    record: dict

    @classmethod
    def build(cls, store, C, p, bank, Wpilot, score_ids, allowed_sources):
        c0, w0 = time.process_time(), time.perf_counter()
        menu = store.menu
        stats, records = [], []
        bounds = np.array([np.linalg.norm(x, axis=1).max() for x in store.X_by_client])
        for i, ids in enumerate(score_ids):
            known = store.known(i)
            ids = np.asarray(ids, int)
            labels = np.array([known[int(j)] for j in ids])
            X = store.X_by_client[i][ids]
            prediction = probabilities(Wpilot, X)
            local, saved = {}, {}
            for a in allowed_sources:
                kernels = np.stack([menu.kernels[i][h][a] for h in range(menu.n_hypotheses)])
                between, within, beta = [], [], []
                for correction in bank[i][a]:
                    b, v, defect = residual_trace_components(X, labels, prediction, C, correction.Z, kernels)
                    between.append(b); within.append(v); beta.append(defect)
                local[a] = {"between": np.asarray(between), "within": np.asarray(within),
                            "beta": np.asarray(beta), "corrections": bank[i][a]}
                saved[str(a)] = {k: local[a][k].tolist() for k in ("between", "within", "beta")}
            b, v, defect = residual_trace_components(
                X, labels, prediction, C, C, np.eye(menu.K)[None, :, :])
            local[-1] = {"between": float(b[0]), "within": 0., "beta": 0.,
                         "corrections": (gold_correction(C),)}
            saved["-1"] = {"between": float(b[0]), "within": 0., "beta": 0.}
            stats.append(local)
            records.append({"client": i, "score_ids": ids.tolist(), "score_labels": labels.tolist(),
                            "pilot_predictions": prediction.tolist(), "statistics": saved})
        record = {
            "clients": records, "allowed_production_sources": list(allowed_sources),
            "feature_bounds": bounds.tolist(), "between_divisor": "heldout_count_minus_one",
            "production_variance_formula": "(p*alpha)^2*((1/n-1/M)*between+within/n)",
            "within_tool_noise_unchanged_by_pairing": True,
            "score_scope": "Local pilot-conditioned planning surrogate, not global robust MSE or a confidence certificate",
            "heldout_scope": "Label-independent split excludes each scoring label from fitting Wpilot; later adaptive audits can change the remaining population",
            "cpu_seconds": time.process_time() - c0, "wall_seconds": time.perf_counter() - w0,
        }
        return cls(menu, np.asarray(C), np.asarray(p), bank, tuple(stats),
                   tuple(allowed_sources), bounds, record)

    def _counts(self, i, source, room, remaining):
        price = self.menu.gold_prices[i] if source == -1 else self.menu.prices[i, source]
        return min(remaining, int(np.floor((room + 1e-9) / price)))

    def gold_score(self, i, room, remaining, N):
        if remaining == 0:
            return 0., 0
        n = self._counts(i, -1, room, remaining)
        if n < 1:
            return float("inf"), 0
        scale = (self.p[i] * remaining / N) ** 2
        return scale * (1 / n - 1 / remaining) * self.statistics[i][-1]["between"], n

    def options(self, cal, i, room, remaining, N, excluded_source=None):
        """Rank finite, single-source paired plans; every local budget is exact."""
        if remaining == 0:
            return [(0., gold_correction(self.C), 0, {"bias_squared": 0., "variance": 0.})]
        scale = (self.p[i] * remaining / N) ** 2
        result = []
        for a in self.allowed_production_sources:
            if a == excluded_source:
                continue
            n = self._counts(i, a, room, remaining)
            support = confidence_for(cal, i, a)
            if n < 1 or not support:
                continue
            stat = self.statistics[i][a]
            posterior = posterior_for(cal, i, a)
            between, within = stat["between"] @ posterior, stat["within"] @ posterior
            beta = np.max(stat["beta"][:, support], axis=1)
            variance = scale * ((1 / n - 1 / remaining) * between + within / n)
            bias_squared = scale * self.feature_bounds[i] ** 2 * beta ** 2
            for k, correction in enumerate(stat["corrections"]):
                result.append((float(bias_squared[k] + variance[k]), correction, n, {
                    "bias_squared": float(bias_squared[k]), "variance": float(variance[k]),
                    "robust_beta": float(beta[k]), "between": float(between[k]), "within": float(within[k])}))
        score, n = self.gold_score(i, room, remaining, N)
        if n:
            result.append((float(score), gold_correction(self.C), n, {
                "bias_squared": 0., "variance": float(score), "robust_beta": 0.,
                "between": self.statistics[i][-1]["between"], "within": 0.}))
        if not result:
            raise ValueError("No affordable positive-coverage terminal estimator")
        return sorted(result, key=lambda v: (v[0], v[1].source, v[1].hypothesis, v[2]))

    def perfect_information_score(self, cal, i, room, remaining, N, audited_source):
        """Optimistic only within the declared frozen-statistics planning model."""
        if remaining == 0:
            return 0.
        scale = (self.p[i] * remaining / N) ** 2
        if isinstance(cal, SeparateCalibration):
            # Only the likelihood stream receiving the paid audit may improve.
            other = self.options(cal, i, room, remaining, N, excluded_source=audited_source)[0][0]
            best = np.full(self.menu.n_hypotheses, other)
            sources = (audited_source,) if audited_source in self.allowed_production_sources else ()
            posterior = posterior_for(cal, i, audited_source)
        else:
            gold, _ = self.gold_score(i, room, remaining, N)
            best = np.full(self.menu.n_hypotheses, gold)
            sources = self.allowed_production_sources
            posterior = cal.posterior(i)
        for a in sources:
            n = self._counts(i, a, room, remaining)
            if n < 1:
                continue
            stat = self.statistics[i][a]
            scores = scale * (
                self.feature_bounds[i] ** 2 * stat["beta"] ** 2
                + (1 / n - 1 / remaining) * stat["between"] + stat["within"] / n)
            best = np.minimum(best, scores.min(axis=0))
        return float(best @ posterior)


def acquire_residual_policy(store, C, p, *, policy="full", fraction=.1, seed=0,
                            pilot_n=8, pilot_rounds=150, audit_fraction=.2, audit_cap=64,
                            fixed_source=1, delta_Q=.01, delta_M=.05, Rmax=4.):
    """Paid split pilot, predictable calibration, then one frozen production bank."""
    c0, w0 = time.process_time(), time.perf_counter()
    menu, X = store.menu, store.X_by_client
    if any(store.known(i) for i in range(menu.n_clients)):
        raise ValueError("This development protocol starts from empty paid banks")
    budgets = np.array([fraction * len(x) * g for x, g in zip(X, menu.gold_prices)])
    if policy == "gold_bank":
        from family_unknown_controller import acquire_policy
        answer = acquire_policy(store, C, p, policy="gold_bank", fraction=fraction,
                                seed=seed, delta_Q=delta_Q, delta_M=delta_M, Rmax=Rmax)
        answer["pilot"] = None
        answer["residual_workspace"] = None
        answer["optional_audit_gate"] = None
        answer["extra_logical_communication_bytes"] = 0
        return answer
    if policy not in ("full", "no_transfer", "fixed_shared", "conditional_gold"):
        raise ValueError("Unknown residual-development policy")
    if pilot_n < 4 or pilot_n % 2:
        raise ValueError("An even pilot size at least four is required")
    if any(pilot_n >= len(x) or (pilot_n + 1) * g > B + 1e-9
           for x, g, B in zip(X, menu.gold_prices, budgets)):
        raise ValueError("Pilot must leave affordable positive-coverage production")
    train_ids, score_ids, pilot_ids = [], [], []
    spent = np.zeros(menu.n_clients)
    for i, x in enumerate(X):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, 84371]))
        ids = rng.choice(len(x), pilot_n, replace=False)
        store.gold(i, ids, phase="residual_uniform_pilot")
        pilot_ids.append(ids.tolist())
        train_ids.append(ids[:pilot_n // 2].tolist())
        score_ids.append(ids[pilot_n // 2:].tolist())
        spent[i] = pilot_n * menu.gold_prices[i]
    Wpilot, pilot = fit_pilot_head(store, C, p, train_ids, pilot_rounds)
    pilot.update(all_paid_pilot_ids=pilot_ids, score_ids_by_client=score_ids,
                 pilot_size_per_client=pilot_n, cost_by_client=spent.tolist(),
                 split_rule="Uniform ordered pilot; first half trains and second half scores")
    bank = make_correction_bank(menu, C, Rmax=Rmax)
    sources = (fixed_source,) if policy == "fixed_shared" else tuple(range(menu.n_sources))
    if policy == "conditional_gold":
        sources = ()
    workspace = ResidualWorkspace.build(store, C, p, bank, Wpilot, score_ids, sources)
    cal = (SeparateCalibration(menu, delta_Q=delta_Q) if policy == "no_transfer"
           else FiniteCalibration(menu, delta_Q=delta_Q, epoch=store.epoch))
    if policy == "no_transfer":
        quotient = {a: build_task_quotient(menu, C, bank, production_sources=(a,))
                    for a in range(menu.n_sources)}
    elif sources:
        quotient = build_task_quotient(menu, C, bank, production_sources=sources)
    else:
        quotient = None
    audits, gates = [], []
    rng = np.random.default_rng(np.random.SeedSequence([seed, 61721]))
    audit_spent = np.zeros(menu.n_clients)
    for i, x in enumerate(X):
        if policy == "conditional_gold":
            continue
        for t in range(audit_cap):
            remaining = len(store.remaining(i))
            current_room = budgets[i] - spent[i]
            current = workspace.options(cal, i, current_room, remaining, len(x))[0]
            room = min(budgets[i] * audit_fraction - audit_spent[i],
                       current_room - menu.gold_prices[i])
            if room <= 0:
                break
            proposal = choose_audit(store, cal, i, room, rng, tuple(range(menu.n_sources)),
                                    quotient=quotient)
            if proposal is None:
                break
            case, source, kind, information = proposal
            new_gold = int(case not in store.known(i))
            cost = float(menu.prices[i, source] + new_gold * menu.gold_prices[i])
            after_remaining = remaining - new_gold
            optimistic = workspace.perfect_information_score(
                cal, i, current_room - cost, after_remaining, len(x), source)
            stop = optimistic >= current[0] - 1e-15
            gates.append({
                "client": i, "decision": t, "case": case, "source": source, "kind": kind,
                "proposed_price": cost, "new_paid_anchor": bool(new_gold),
                "remaining_before": remaining, "remaining_after_if_bought": after_remaining,
                "current_best_source": current[1].source, "current_score": current[0],
                "perfect_information_score_after_price": optimistic, "stop_without_purchase": stop})
            if stop:
                break
            receipt = store.audit(i, case, source)
            cal.update(receipt)
            actual = receipt.gold_price + receipt.tool_price
            if abs(actual - cost) > 1e-9:
                raise ArithmeticError("Proposed audit price did not match its receipt")
            spent[i] += actual
            audit_spent[i] += actual
            audits.append({"client": i, "case": case, "source": source, "kind": kind,
                           "cost": float(actual), "expected_information": information})
    choices, counts, supports, allocation = [], [], [], []
    for i, x in enumerate(X):
        best = workspace.options(cal, i, budgets[i] - spent[i],
                                 len(store.remaining(i)), len(x))[0]
        correction, n = best[1], best[2]
        support = confidence_for(cal, i, correction.source) if correction.source >= 0 else tuple(range(menu.n_hypotheses))
        choices.append(correction); counts.append(n); supports.append(support)
        allocation.append({
            "client": i, "source": correction.source, "correction_hypothesis": correction.hypothesis,
            "count": n, "selection_score": best[0], "score_components": best[3],
            "pilot_cost": float(pilot_n * menu.gold_prices[i]),
            "optional_calibration_cost": float(audit_spent[i]),
            "local_budget": float(budgets[i]), "source_confidence_support": list(support)})
    plan = freeze_moment_plan(
        menu, X, p, C, [store.known(i) for i in range(menu.n_clients)],
        supports, choices, counts, delta_M=delta_M, delta_Q=delta_Q,
        Rmax=Rmax, epoch=store.epoch, remaining_budget=float(budgets.sum() - store.total_cost))
    moment = acquire_moment(store, plan, index_seed=seed + 81923)
    for i, budget in enumerate(budgets):
        actual = sum(event["price"] for event in store.ledger if event.get("client") == i)
        if actual > budget + 1e-7:
            raise ArithmeticError("Local hard budget exceeded")
    quotient_record = ({str(a): q.record() for a, q in quotient.items()}
                       if isinstance(quotient, dict) else quotient.record() if quotient is not None else None)
    # Planning summaries are serialized in the measured acquisition interval.
    import json
    planner_payload = json.dumps({"allocation": allocation, "pilot": pilot, "gate": gates,
                                 "workspace": workspace.record, "calibration": cal.record(),
                                 "quotient": quotient_record}, separators=(",", ":"), allow_nan=False).encode()
    result = {
        "moment": moment, "allocation": allocation, "calibration": cal.record(), "audits": audits,
        "pilot": pilot, "residual_workspace": workspace.record, "optional_audit_gate": gates,
        "task_quotient": quotient_record, "policy": policy, "budget": float(budgets.sum()),
        "resources": store.resources(), "serialized_planner_bytes": len(planner_payload),
        "extra_logical_communication_bytes": pilot["logical_training_bytes"]
            + pilot["logical_curvature_setup_bytes"] + len(planner_payload),
        "controller_and_acquisition_cpu_seconds": time.process_time() - c0,
        "controller_and_acquisition_wall_seconds": time.perf_counter() - w0,
        "scope": "Paid split-pilot local residual planning; final paired-gradient fixed-W expectation only",
        "global_robust_MSE_optimization_claim": False,
        "pilot_variance_is_confidence_certificate": False,
        "old_exact_H_uniform_gradient_certificate_applies": False,
        "audit_gate_scope": "Frozen pilot-statistics model only; accounts for new-anchor alpha and price, not future covariance learning or test loss",
    }
    return result
