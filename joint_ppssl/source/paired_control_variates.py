"""Paid calibrated paired-control acquisition: separate development revision.

The fixed-W mean identity is the standard prediction-powered control-variate
identity. What is optimized here is the paid pilot-conditioned source, counts
and power. Calibration uncertainty affects that planning model, not the mean
identity. No cached uniform-gradient or adaptive-reuse theorem is asserted.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
import numpy as np

from federated_learning import probabilities
from stochastic_calibration import FiniteCalibration
from stochastic_moments import make_correction_bank
from family_quotient_controller import (
    SeparateCalibration, posterior_for, confidence_for, choose_audit,
)
from committed_calibration_controller import SingleSourceCalibration
from task_quotient_information import build_task_quotient
from pilot_residual_controller import fit_pilot_head


def control_trace_components(X, labels, prediction, C, D, kernels):
    """Per-h finite-population trace surrogates from held-out paid labels.

    Each hypothesis is centered before averaging over its planning posterior.
    The within-tool variance is integrated from Q, not from fitted receipts.
    Between terms use divisor m-1; they enter with 1/n-1/M in production.
    """
    X = np.asarray(X, float)
    labels = np.asarray(labels, int)
    prediction, C, D, Q = map(lambda x: np.asarray(x, float), (prediction, C, D, kernels))
    m = len(X)
    if m < 2 or len(labels) != m or prediction.shape != (m, len(C)):
        raise ValueError("At least two matching held-out paid scoring cases required")
    target = C[:, labels].T
    g = (prediction - target)[:, :, None] * X[:, None, :]
    gc = g - g.mean(axis=0)
    Vg = float(np.sum(gc * gc) / (m - 1))
    means = np.einsum("ru,huk->hrk", D, Q, optimize=True)
    decoded = means[:, :, labels].transpose(0, 2, 1)
    h = (prediction[None, :, :] - decoded)[:, :, :, None] * X[None, :, None, :]
    hc = h - h.mean(axis=1, keepdims=True)
    covariance = np.sum(hc * gc[None, :, :, :], axis=(1, 2, 3)) / (m - 1)
    Vh = np.sum(hc * hc, axis=(1, 2, 3)) / (m - 1)
    second = np.einsum("u,huk->hk", np.sum(D * D, axis=0), Q, optimize=True)
    noise = np.mean((second[:, labels] - np.sum(decoded * decoded, axis=2))
                    * np.sum(X * X, axis=1)[None, :], axis=1)
    if np.min(noise) < -1e-10:
        raise ArithmeticError("Negative within-tool variance beyond roundoff")
    return Vg, covariance, Vh, np.maximum(noise, 0.)


def optimal_count_power(gold_variance, covariance, weak_variance, noise_variance,
                        *, remaining, room, gold_price, source_price):
    """Exact integer count search within the declared finite planning model.

    Leading dimensions index decoders and optionally hypotheses. For each nR,
    the largest affordable nS minimizes variance at every fixed power. The
    power is then clipped analytically. A true gold-only endpoint is compared
    separately by ControlWorkspace; lambda-zero weak plans are never purchased.
    """
    M = int(remaining)
    if M < 1:
        raise ValueError("Positive remaining population required")
    cov, vh, vn = np.broadcast_arrays(np.asarray(covariance, float),
                                      np.asarray(weak_variance, float),
                                      np.asarray(noise_variance, float))
    maximum = min(M, int(np.floor((room - source_price + 1e-9) /
                                  (gold_price + source_price))))
    if maximum < 1:
        shape = cov.shape
        return (np.full(shape, np.inf), np.zeros(shape),
                np.zeros(shape, int), np.zeros(shape, int))
    nR = np.arange(1, maximum + 1, dtype=int)
    nS = np.minimum(M, np.floor((room - (gold_price + source_price) * nR + 1e-9)
                               / source_price).astype(int))
    valid = nS >= 1
    nR, nS = nR[valid], nS[valid]
    a, b = 1. / nR - 1. / M, 1. / nS - 1. / M
    denominator = (a + b) * vh[..., None] + (1. / nR + 1. / nS) * vn[..., None]
    numerator = a * cov[..., None]
    power = np.divide(numerator, denominator, out=np.zeros_like(denominator),
                      where=denominator > 0)
    power = np.clip(power, 0., 1.)
    variance = a * float(gold_variance) - 2 * power * numerator + power ** 2 * denominator
    if np.min(variance) < -1e-9:
        raise ArithmeticError("Planning covariance is not positive semidefinite")
    variance = np.maximum(variance, 0.)
    # Zero power is represented by a cheaper, reallocated gold endpoint.
    variance = np.where(power > 0., variance, np.inf)
    idx = np.argmin(variance, axis=-1)
    pick = lambda x: np.take_along_axis(x, idx[..., None], axis=-1)[..., 0]
    return pick(variance), pick(power), nR[idx], nS[idx]


@dataclass
class ControlWorkspace:
    menu: object
    C: np.ndarray
    p: np.ndarray
    bank: tuple
    statistics: tuple
    allowed_sources: tuple
    record: dict

    @classmethod
    def build(cls, store, C, p, bank, Wpilot, score_ids, allowed_sources):
        c0, w0 = time.process_time(), time.perf_counter()
        statistics, records = [], []
        for i, ids in enumerate(score_ids):
            ids = np.asarray(ids, int)
            known = store.known(i)
            y = np.array([known[int(j)] for j in ids], int)
            X = store.X_by_client[i][ids]
            prediction = probabilities(Wpilot, X)
            local, saved = {}, {}
            Vg = None
            for source in allowed_sources:
                Q = np.stack([store.menu.kernels[i][h][source]
                              for h in range(store.menu.n_hypotheses)])
                covariance, weak_variance, noise = [], [], []
                for correction in bank[i][source]:
                    vg, cov, vh, vn = control_trace_components(X, y, prediction, C, correction.Z, Q)
                    Vg = vg
                    covariance.append(cov); weak_variance.append(vh); noise.append(vn)
                local[source] = {
                    "covariance": np.array(covariance), "weak_between": np.array(weak_variance),
                    "weak_noise": np.array(noise), "corrections": bank[i][source],
                }
                saved[str(source)] = {key: local[source][key].tolist()
                                      for key in ("covariance", "weak_between", "weak_noise")}
            if Vg is None:
                raise ValueError("At least one eligible source required for this planning workspace")
            local[-1] = {"gold_between": Vg}
            statistics.append(local)
            records.append({"client": i, "score_ids": ids.tolist(), "score_labels": y.tolist(),
                            "pilot_predictions": prediction.tolist(), "gold_between": Vg,
                            "statistics": saved})
        record = {
            "clients": records, "allowed_sources": list(allowed_sources),
            "between_divisor": "heldout_count_minus_one",
            "posterior_averaging": "Center within each h, then average traces over the paid planning posterior",
            "fresh_noise_model": "Integrate Q_h on held-out gold labels; no reused fitted residual treated as fresh",
            "variance_formula": "(p*alpha)^2*[a*Vg-2*a*lambda*Cov+(a+b)*lambda^2*Vh+(1/nR+1/nS)*lambda^2*Vnoise]",
            "a": "1/nR-1/M", "b": "1/nS-1/M",
            "statistical_certificate": False,
            "scope": "Frozen split-pilot posterior-predictive planning model, potentially unrepresentative after adaptive audits",
            "cpu_seconds": time.process_time() - c0, "wall_seconds": time.perf_counter() - w0,
        }
        return cls(store.menu, np.asarray(C), np.asarray(p), bank, tuple(statistics),
                   tuple(allowed_sources), record)

    def gold_option(self, i, room, remaining, N):
        if remaining == 0:
            return {"source": -1, "hypothesis": -1, "power": 0., "nR": 0, "nS": 0,
                    "score": 0., "production_price": 0., "Z": self.C.tolist(), "components": {}}
        n = min(remaining, int(np.floor((room + 1e-9) / self.menu.gold_prices[i])))
        if n < 1:
            return None
        vg = self.statistics[i][-1]["gold_between"]
        score = (self.p[i] * remaining / N) ** 2 * (1 / n - 1 / remaining) * vg
        return {"source": -1, "hypothesis": -1, "power": 0., "nR": int(n), "nS": 0,
                "score": float(score), "production_price": float(n * self.menu.gold_prices[i]),
                "Z": self.C.tolist(), "components": {"gold_between": vg,
                "covariance": 0., "weak_between": 0., "weak_noise": 0.}}

    def options(self, cal, i, room, remaining, N, excluded_source=None):
        gold = self.gold_option(i, room, remaining, N)
        options = [gold] if gold is not None else []
        if remaining == 0:
            return options
        scale = (self.p[i] * remaining / N) ** 2
        vg = self.statistics[i][-1]["gold_between"]
        for source in self.allowed_sources:
            if source == excluded_source:
                continue
            s = self.statistics[i][source]
            post = posterior_for(cal, i, source)
            cov, vh, vn = (s[key] @ post for key in ("covariance", "weak_between", "weak_noise"))
            variances, powers, nr, ns = optimal_count_power(
                vg, cov, vh, vn, remaining=remaining, room=room,
                gold_price=self.menu.gold_prices[i], source_price=self.menu.prices[i, source])
            for j, correction in enumerate(s["corrections"]):
                if not np.isfinite(variances[j]):
                    continue
                options.append({
                    "source": int(source), "hypothesis": int(correction.hypothesis),
                    "power": float(powers[j]), "nR": int(nr[j]), "nS": int(ns[j]),
                    "score": float(scale * variances[j]), "Z": correction.Z.tolist(),
                    "production_price": float(nr[j] * self.menu.gold_prices[i]
                        + (nr[j] + ns[j]) * self.menu.prices[i, source]),
                    "components": {"gold_between": vg, "covariance": float(cov[j]),
                                   "weak_between": float(vh[j]), "weak_noise": float(vn[j])},
                })
        if not options:
            raise ValueError("No affordable positive-coverage control or gold estimator")
        return sorted(options, key=lambda x: (x["score"], x["source"], x["hypothesis"], x["nR"], x["nS"]))

    def perfect_information_score(self, cal, i, room, remaining, N, audited_source):
        """Optimistic only inside the declared frozen-statistics planning model."""
        if remaining == 0:
            return 0.
        if isinstance(cal, SeparateCalibration):
            best = np.full(self.menu.n_hypotheses,
                           self.options(cal, i, room, remaining, N, excluded_source=audited_source)[0]["score"])
            sources = (audited_source,) if audited_source in self.allowed_sources else ()
            post = posterior_for(cal, i, audited_source)
        else:
            gold = self.gold_option(i, room, remaining, N)
            best = np.full(self.menu.n_hypotheses, gold["score"] if gold else np.inf)
            sources = self.allowed_sources
            post = cal.posterior(i)
        scale = (self.p[i] * remaining / N) ** 2
        vg = self.statistics[i][-1]["gold_between"]
        for source in sources:
            s = self.statistics[i][source]
            variances, _, _, _ = optimal_count_power(
                vg, s["covariance"], s["weak_between"], s["weak_noise"],
                remaining=remaining, room=room, gold_price=self.menu.gold_prices[i],
                source_price=self.menu.prices[i, source])
            best = np.minimum(best, scale * variances.min(axis=0))
        return float(best @ post)


def acquire_paired_control_policy(store, C, p, *, policy="full", fraction=.1, seed=0,
                                 pilot_n=16, pilot_rounds=150, audit_fraction=.2,
                                 audit_cap=64, fixed_source=1, delta_Q=.01, Rmax=4.):
    """Buy a split pilot, optional predictable calibration, then independent R/S."""
    c0, w0 = time.process_time(), time.perf_counter()
    menu, X = store.menu, store.X_by_client
    C, p = np.asarray(C, float), np.asarray(p, float)
    if policy not in ("full", "no_transfer", "prior", "fixed_shared", "fixed_independent"):
        raise ValueError("Unknown paired-control policy")
    if store.epoch != 0 or store.total_cost or any(store.known(i) for i in range(menu.n_clients)):
        raise ValueError("This development protocol starts with empty paid banks at epoch zero")
    if pilot_n < 4 or pilot_n % 2 or not 0 < fraction <= 1:
        raise ValueError("An even split pilot and positive budget are required")
    budgets = np.array([fraction * len(x) * g for x, g in zip(X, menu.gold_prices)])
    if any(pilot_n >= len(x) or (pilot_n + 1) * g > B + 1e-9
           for x, g, B in zip(X, menu.gold_prices, budgets)):
        raise ValueError("Pilot must leave positive-coverage production affordable")
    train_ids, score_ids, pilot_ids = [], [], []
    spent = np.zeros(menu.n_clients)
    for i, x in enumerate(X):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, 84371]))
        ids = rng.choice(len(x), pilot_n, replace=False)
        store.gold(i, ids, phase="control_uniform_pilot")
        pilot_ids.append(ids.tolist())
        train_ids.append(ids[:pilot_n // 2].tolist())
        score_ids.append(ids[pilot_n // 2:].tolist())
        spent[i] = pilot_n * menu.gold_prices[i]
    Wpilot, pilot = fit_pilot_head(store, C, p, train_ids, pilot_rounds)
    pilot.update(all_paid_pilot_ids=pilot_ids, score_ids_by_client=score_ids,
                 pilot_size_per_client=pilot_n, cost_by_client=spent.tolist(),
                 split_rule="Uniform ordered pilot: first half fits, second half scores")
    bank = make_correction_bank(menu, C, Rmax=Rmax)
    sources = (int(fixed_source),) if policy.startswith("fixed_") else tuple(range(menu.n_sources))
    if any(a not in range(menu.n_sources) for a in sources):
        raise ValueError("Unknown committed production source")
    workspace = ControlWorkspace.build(store, C, p, bank, Wpilot, score_ids, sources)
    if policy == "no_transfer":
        cal = SeparateCalibration(menu, delta_Q=delta_Q)
        quotient = {a: build_task_quotient(menu, C, bank, production_sources=(a,))
                    for a in range(menu.n_sources)}
    else:
        cal = (SingleSourceCalibration(menu, fixed_source, delta_Q=delta_Q, epoch=store.epoch)
               if policy == "fixed_independent" else FiniteCalibration(menu, delta_Q=delta_Q, epoch=store.epoch))
        quotient = build_task_quotient(menu, C, bank, production_sources=sources)
    allowed_audits = sources if policy == "fixed_independent" else tuple(range(menu.n_sources))
    audits, gates = [], []
    rng = np.random.default_rng(np.random.SeedSequence([seed, 61721]))
    audit_spent = np.zeros(menu.n_clients)
    for i, x in enumerate(X):
        if policy == "prior":
            continue
        for t in range(audit_cap):
            M = len(store.remaining(i))
            room = budgets[i] - spent[i]
            current = workspace.options(cal, i, room, M, len(x))[0]
            audit_room = min(budgets[i] * audit_fraction - audit_spent[i], room - menu.gold_prices[i])
            if audit_room <= 0:
                break
            proposal = choose_audit(store, cal, i, audit_room, rng, allowed_audits, quotient=quotient)
            if proposal is None:
                break
            case, source, kind, information = proposal
            new_gold = int(case not in store.known(i))
            price = float(menu.prices[i, source] + new_gold * menu.gold_prices[i])
            optimistic = workspace.perfect_information_score(cal, i, room - price, M - new_gold, len(x), source)
            stop = optimistic >= current["score"] - 1e-15
            gates.append({"client": i, "decision": t, "case": case, "source": source, "kind": kind,
                          "proposed_price": price, "new_paid_anchor": bool(new_gold),
                          "remaining_before": M, "remaining_after_if_bought": M - new_gold,
                          "current_best_source": current["source"], "current_score": current["score"],
                          "perfect_information_score_after_price": optimistic, "stop_without_purchase": stop})
            if stop:
                break
            receipt = store.audit(i, case, source)
            cal.update(receipt)
            actual = receipt.gold_price + receipt.tool_price
            if abs(actual - price) > 1e-9:
                raise ArithmeticError("Predictably proposed audit and actual charge differ")
            spent[i] += actual; audit_spent[i] += actual
            audits.append({"client": i, "case": case, "source": source, "kind": kind,
                           "cost": float(actual), "expected_information": information})
    local_plans = []
    for i, x in enumerate(X):
        A = store.known(i)
        U = store.remaining(i)
        choice = workspace.options(cal, i, budgets[i] - spent[i], len(U), len(x))[0]
        choice.update(client=i, N=len(x), p=float(p[i]), alpha=len(U) / len(x),
                      known_ids=sorted(A), known_labels=[A[j] for j in sorted(A)], remaining_ids=U.tolist(),
                      pilot_cost=float(pilot_n * menu.gold_prices[i]),
                      optional_calibration_cost=float(audit_spent[i]), local_budget=float(budgets[i]),
                      source_confidence_support=list(confidence_for(cal, i, choice["source"]))
                          if choice["source"] >= 0 else list(range(menu.n_hypotheses)))
        local_plans.append(choice)
    plan = {"C": C.tolist(), "p": p.tolist(), "clients": local_plans, "epoch": store.epoch,
            "menu_sha256": menu.sha256, "before_production_ledger_index": len(store.ledger),
            "R_S_sampling": "Independent uniform without-replacement streams from frozen U; overlap allowed",
            "freshness": "One fresh tool call in each stream, including separately paid calls on overlapping IDs",
            "index_seed": int(seed), "source_decoder_power_counts_frozen": True}
    # The decoded committed packet is the actual input to production.
    payload = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    plan = json.loads(payload)
    plan_sha = hashlib.sha256(payload).hexdigest()
    production = []
    for local in plan["clients"]:
        i, source = local["client"], local["source"]
        U = np.array(local["remaining_ids"], int)
        nr, ns, power = local["nR"], local["nS"], local["power"]
        R = np.random.default_rng(np.random.SeedSequence([seed, i, 95431, 0])).choice(U, nr, replace=False)
        S = np.random.default_rng(np.random.SeedSequence([seed, i, 95431, 1])).choice(U, ns, replace=False)
        y = store.gold(i, R, phase="control_residual_gold", retain=False) if nr else np.empty(0, int)
        if source >= 0:
            if not power > 0 or nr < 1 or ns < 1:
                raise ArithmeticError("A weak stream must have positive frozen power and coverage")
            r_batch = store.tools(i, R, source, phase="control_residual_weak")
            s_batch = store.tools(i, S, source, phase="control_weak_only")
            ur, us = r_batch.outcomes.tolist(), s_batch.outcomes.tolist()
            cr, cs = list(r_batch.call_ids), list(s_batch.call_ids)
        else:
            if power != 0 or ns != 0:
                raise ArithmeticError("Gold endpoint must not purchase unused weak evidence")
            ur, us, cr, cs = [], [], [], []
        production.append({"client": i, "source": source, "R_ids": R.tolist(), "R_labels": y.tolist(),
                           "S_ids": S.tolist(), "R_outcomes": ur, "S_outcomes": us,
                           "R_call_ids": cr, "S_call_ids": cs,
                           "overlap_ids": np.intersect1d(R, S).tolist()})
    # All original A terms were frozen before R. Newly paid R is retained only now.
    store.retain_pending()
    for i, budget in enumerate(budgets):
        actual = sum(event["price"] for event in store.ledger if event.get("client") == i)
        if actual > budget + 1e-7:
            raise ArithmeticError("Local hard budget exceeded")
    quotient_record = ({str(a): q.record() for a, q in quotient.items()}
                       if isinstance(quotient, dict) else quotient.record())
    auxiliary_packet = json.dumps({"pilot": pilot, "workspace": workspace.record,
        "gates": gates, "calibration": cal.record(), "quotient": quotient_record},
        separators=(",", ":"), allow_nan=False).encode()
    return {
        "plan": plan, "plan_sha256": plan_sha, "production": production,
        "allocation": plan["clients"], "calibration": cal.record(), "audits": audits,
        "pilot": pilot, "control_workspace": workspace.record, "optional_audit_gate": gates,
        "task_quotient": quotient_record, "policy": policy, "budget": float(budgets.sum()),
        "resources": store.resources(), "serialized_plan_bytes": len(payload),
        "serialized_auxiliary_bytes": len(auxiliary_packet),
        "extra_logical_communication_bytes": len(payload) + len(auxiliary_packet)
            + pilot["logical_training_bytes"] + pilot["logical_curvature_setup_bytes"],
        "controller_and_acquisition_cpu_seconds": time.process_time() - c0,
        "controller_and_acquisition_wall_seconds": time.perf_counter() - w0,
        "fixed_W_unbiased_for_any_frozen_D": True,
        "fresh_adaptive_reuse_unbiased_claim": False,
        "pilot_variance_is_certificate": False,
        "scope": "Paid calibrated cost/variance allocation within existing paired-control identity",
        "audit_gate_scope": "Frozen split-pilot model including new-anchor alpha and price; not a test-loss value guarantee",
    }


@dataclass(frozen=True)
class ControlBank:
    clients: tuple
    moment: np.ndarray
    public_gram: np.ndarray
    sample_gram: np.ndarray
    public_L: float
    sample_L: float
    record: dict
    setup_cpu_seconds: float
    setup_wall_seconds: float


def build_control_bank(public, acquisition):
    """Construct a convex empirical-H bank from paid frozen arrays only."""
    c0, w0 = time.process_time(), time.perf_counter()
    plan = acquisition["plan"]
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(canonical).hexdigest() != acquisition["plan_sha256"]:
        raise ValueError("Frozen production plan digest changed")
    C, p = np.array(plan["C"], float), np.array(plan["p"], float)
    if not np.array_equal(p, public.weights):
        raise ValueError("Original client weights changed")
    clients, rows = [], []
    Mhat = np.zeros((len(C), public.train[0].shape[1]))
    Gs = np.zeros((Mhat.shape[1], Mhat.shape[1]))
    for i, (X, local, obs) in enumerate(zip(public.train, plan["clients"], acquisition["production"])):
        if (local["client"] != i or obs["client"] != i or obs["source"] != local["source"]
                or local["N"] != len(X) or local["p"] != p[i]):
            raise ValueError("Original pool identity changed")
        A, yA = np.array(local["known_ids"], int), np.array(local["known_labels"], int)
        U = set(local["remaining_ids"])
        R, yR, S = np.array(obs["R_ids"], int), np.array(obs["R_labels"], int), np.array(obs["S_ids"], int)
        lam, alpha, D = float(local["power"]), float(local["alpha"]), np.array(local["Z"], float)
        if (len(set(A)) != len(A) or set(A) & U or set(A) | U != set(range(len(X)))
                or len(R) != local["nR"] or len(S) != local["nS"] or len(yR) != len(R)
                or len(set(R)) != len(R) or len(set(S)) != len(S)
                or not set(R) <= U or not set(S) <= U or not 0 <= lam <= 1
                or abs(alpha - len(U) / len(X)) > 1e-14):
            raise ValueError("Invalid frozen A/U/R/S decomposition")
        if abs(D.sum(axis=0) - 1.).max() > 1e-10:
            raise ValueError("Affine decoder mass is not one")
        if local["source"] >= 0:
            ur, us = np.array(obs["R_outcomes"], int), np.array(obs["S_outcomes"], int)
            cr, cs = obs["R_call_ids"], obs["S_call_ids"]
            if (len(ur) != len(R) or len(us) != len(S) or len(cr) != len(R) or len(cs) != len(S)
                    or len(set(cr)) != len(cr) or len(set(cs)) != len(cs) or set(cr) & set(cs)):
                raise ValueError("Fresh independent stream records are incomplete or reused")
            Fr, Fs = D[:, ur].T, D[:, us].T
        else:
            if (lam != 0 or len(S) or obs["R_outcomes"] or obs["R_call_ids"]
                    or obs["S_outcomes"] or obs["S_call_ids"]):
                raise ValueError("Gold endpoint cannot contain weak purchases")
            Fr, Fs = np.zeros((len(R), len(C))), np.empty((0, len(C)))
        XA, XR, XS = X[A], X[R], X[S]
        TA, TR = C[:, yA].T, C[:, yR].T
        client = {"p": float(p[i]), "N": len(X), "alpha": alpha, "power": lam,
                  "X_A": XA, "T_A": TA, "X_R": XR, "T_R": TR, "F_R": Fr,
                  "X_S": XS, "F_S": Fs, "D": D, "A_ids": A, "R_ids": R, "S_ids": S}
        localM = p[i] / len(X) * TA.T @ XA
        localG = p[i] / len(X) * XA.T @ XA
        if len(R):
            localM += p[i] * alpha / len(R) * (TR - lam * Fr).T @ XR
            localG += p[i] * alpha * (1 - lam) / len(R) * XR.T @ XR
        if len(S):
            localM += p[i] * alpha * lam / len(S) * Fs.T @ XS
            localG += p[i] * alpha * lam / len(S) * XS.T @ XS
        if U and not len(R):
            raise ValueError("Every nonempty remaining client needs trusted residual coverage")
        clients.append(client); Mhat += localM; Gs += localG
        rows.append({"client": i, "power": lam, "original_p": float(p[i]), "original_N": len(X),
                     "alpha": alpha, "A_ids": A.tolist(), "R_ids": R.tolist(), "S_ids": S.tolist(),
                     "local_label_moment": localM.tolist(), "local_sample_gram": localG.tolist()})
    Gp = sum(pi * x.T @ x / len(x) for pi, x in zip(p, public.train))
    Lp, Ls = float(.5 * np.linalg.eigvalsh(Gp)[-1]), float(.5 * np.linalg.eigvalsh(Gs)[-1])
    if min(Lp, Ls) <= 0 or not np.isfinite(Lp + Ls):
        raise ValueError("Positive finite sample curvature required")
    d = Mhat.shape[1]
    record = {"clients": rows, "sample_gram": Gs.tolist(), "public_gram": Gp.tolist(),
              "sample_L": Ls, "public_L": Lp, "step": 1 / Ls,
              "logical_curvature_setup_bytes": int((len(clients) * d * d + len(clients)) * 8),
              "fixed_W_mean_scope": "Conditional on paid A and the frozen plan, exact original p/N gradient mean for any D",
              "sampled_objective_convex": True, "finite_minimum_guaranteed": False,
              "uniform_cached_gradient_certificate": False, "adaptive_reuse_unbiased_updates": False}
    return ControlBank(tuple(clients), Mhat, Gp, Gs, Lp, Ls, record,
                       time.process_time() - c0, time.perf_counter() - w0)


def control_gradient(W, bank):
    """Form paired per-case residuals locally before aggregating client matrices."""
    result = np.zeros_like(W)
    for b in bank.clients:
        local = np.zeros_like(W)
        if len(b["X_A"]):
            local += (probabilities(W, b["X_A"]) - b["T_A"]).T @ b["X_A"] / b["N"]
        if len(b["X_R"]):
            pr = probabilities(W, b["X_R"])
            residual = pr - b["T_R"]
            if b["power"]:
                residual -= b["power"] * (pr - b["F_R"])
            local += b["alpha"] * residual.T @ b["X_R"] / len(b["X_R"])
        if len(b["X_S"]) and b["power"]:
            local += b["alpha"] * b["power"] * (probabilities(W, b["X_S"]) - b["F_S"]).T @ b["X_S"] / len(b["X_S"])
        result += b["p"] * local
    return result


def train_control_trajectory(bank, round_grid):
    c0, w0 = time.process_time(), time.perf_counter()
    W = np.zeros_like(bank.moment)
    step = 1 / bank.sample_L
    models, records = {}, {}
    for t in range(1, max(round_grid) + 1):
        grad = control_gradient(W, bank)
        W -= step * grad
        if not np.isfinite(W).all():
            raise FloatingPointError("Nonfinite paired-control model")
        if t in round_grid:
            models[t] = W.copy()
            records[t] = {"rounds": t, "step": step, "sample_L": bank.sample_L,
                          "training_cpu_seconds": time.process_time() - c0,
                          "training_wall_seconds": time.perf_counter() - w0,
                          "last_used_gradient_norm": float(np.linalg.norm(grad)),
                          "logical_training_bytes": int(t * (len(bank.clients) + 1) * W.size * 8),
                          "paired_residual_formed_locally": True}
    return models, records


def matched_online_bank(bank, C):
    """Same purchases/decoder/counts, Eq12 scalar-power attribution control.

    This is a corrected-teacher PP-SSL adaptation; signed D is not represented
    as the original probability-valued teacher. Separate standard PP-SSL arms
    retain their original charged probability decoder and acquisition rules.
    """
    from charged_multifidelity import PPClientBank, ChargedPPBank
    c0, w0 = time.process_time(), time.perf_counter()
    banks = []
    d = bank.moment.shape[1]
    G0, G1 = np.zeros((d, d)), np.zeros((d, d))
    for b in bank.clients:
        Gp = b["p"] / b["N"] * b["X_A"].T @ b["X_A"]
        Gr = b["p"] * b["alpha"] / len(b["X_R"]) * b["X_R"].T @ b["X_R"] if len(b["X_R"]) else np.zeros_like(Gp)
        Gs = b["p"] * b["alpha"] / len(b["X_S"]) * b["X_S"].T @ b["X_S"] if len(b["X_S"]) else Gr
        G0 += Gp + Gr; G1 += Gp + Gs
        banks.append(PPClientBank(b["p"], b["N"], b["X_A"], b["T_A"],
                     b["X_R"], b["T_R"], b["F_R"], b["X_S"], b["F_S"], b["D"],
                     b["A_ids"], b["R_ids"], b["S_ids"],
                     np.setdiff1d(np.arange(b["N"]), b["A_ids"])))
    L = float(.5 * max(np.linalg.eigvalsh(G0)[-1], np.linalg.eigvalsh(G1)[-1]))
    setup = {"safe_step": 1 / L, "sampled_safe_L": L,
             "lambda0_gram": G0.tolist(), "lambda1_gram": G1.tolist(),
             "logical_curvature_setup_bytes": int((2 * len(banks) * d * d + len(banks)) * 8),
             "bank_setup_cpu_seconds": time.process_time() - c0,
             "bank_setup_wall_seconds": time.perf_counter() - w0,
             "scope": "Same acquired bank; signed corrected teacher and independent overlapping streams are explicit adaptations"}
    return ChargedPPBank(tuple(banks), np.asarray(C), {"same_bank_power_attribution": True}, {}), setup
