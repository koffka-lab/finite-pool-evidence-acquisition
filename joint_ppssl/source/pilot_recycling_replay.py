"""Paid-bank-only deterministic pilot recycling and common residual execution.

The theorem concerns an unconditional mean at a fixed W.  It does not give a
conditional-on-pilot or adaptive-iterate guarantee.  No acquisition interface
is imported or called by this module.  Historical references are repacked by
the same operator, without changing their paid observations or training rule.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import time
import numpy as np
from federated_learning import probabilities
from paired_control_variates import build_control_bank
from paired_gradient_replay import build_paired_bank
from ppssl_safe_step_replay import reconstruct_paid_ppbank


@dataclass(frozen=True)
class ResidualOperator:
    X: np.ndarray
    weights: np.ndarray
    targets: np.ndarray
    client_slices: tuple
    moment: np.ndarray
    sample_gram: np.ndarray
    sample_L: float
    public_L: float
    record: dict


@dataclass(frozen=True)
class OnlineOperator:
    X: np.ndarray
    clients: tuple
    shape: tuple
    sample_L: float
    public_L: float
    record: dict


def public_gamma(N, m, cap, multiplier):
    """Only deterministic public quantities enter this reference power."""
    N, m = int(N), int(m)
    cap, multiplier = float(cap), float(multiplier)
    nominal = int(np.floor(N * cap + 1e-12))
    if not (0 < m < N and m <= nominal <= N and np.isfinite(multiplier) and multiplier >= 0):
        raise ValueError("Invalid public pooling reference")
    base = m * (N - nominal) / ((N - m) * nominal)
    return float(np.clip(multiplier * base, 0., 1.)), float(base), nominal


def _pack(public, C, weights, targets, details, *, public_L, scope):
    """Combine repeated public rows while keeping each paid affine term."""
    xs, ws, ts, slices = [], [], [], []
    offset = 0
    for i, (X, w, t) in enumerate(zip(public.train, weights, targets)):
        if (w.shape != (len(X),) or t.shape != (len(X), len(C))
                or not np.isfinite(w).all() or not np.isfinite(t).all()
                or np.min(w) < -1e-14 or abs(w.sum() - public.weights[i]) > 1e-10
                or np.max(np.abs(t.sum(axis=1) - w)) > 1e-10):
            raise ValueError("Nonnegative prediction/affine task mass contract failed")
        # A zero-prediction-weight row can retain a signed affine target.
        ids = np.flatnonzero((w > 0) | np.any(t != 0, axis=1))
        xs.append(X[ids]); ws.append(w[ids]); ts.append(t[ids])
        slices.append(slice(offset, offset + len(ids))); offset += len(ids)
        details[i].update(active_ids=ids.tolist(), prediction_weight_sum=float(w.sum()),
                          affine_mass_max_error=float(np.max(np.abs(t.sum(axis=1) - w))))
    X, w, target = np.concatenate(xs), np.concatenate(ws), np.concatenate(ts)
    gram = X.T @ (w[:, None] * X)
    L = float(.5 * np.linalg.eigvalsh(gram)[-1])
    if not np.isfinite(L) or L <= 0:
        raise ValueError("Positive sampled smoothness required")
    moment = target.T @ X
    d = X.shape[1]
    record = {"clients": details, "n_clients": len(slices), "sample_L": L,
              "public_L": float(public_L), "step": 1 / L,
              "sampled_rows_after_duplicate_aggregation": len(X),
              "prediction_weight_sum": float(w.sum()),
              "logical_curvature_setup_bytes": int((len(slices) * d * d + len(slices)) * 8),
              "execution": "One batched probability evaluation; per-case weighted residuals before client-matrix aggregation",
              "fixed_W_mean_scope": scope, "adaptive_reuse_unbiased_updates": False,
              "conditional_on_initial_pilot_unbiased_claim": False,
              "uniform_cached_gradient_certificate": False,
              "finite_minimum_guaranteed": False}
    return ResidualOperator(X, w, target, tuple(slices), moment, gram, L, float(public_L), record)


def build_recycled_operator(public, paid, *, multiplier, candidate_cap):
    """Use initial uniform pilot labels only; optional audit anchors stay in Gc."""
    c0, w0 = time.process_time(), time.perf_counter()
    acq = paid["acquisition"]
    if "plan" not in acq or "pilot" not in acq:
        raise ValueError("Only the frozen fixed-local-power control banks are eligible")
    bank = build_control_bank(public, acq)
    C = np.asarray(acq["plan"]["C"], float)
    if abs(float(paid["recipe"]["budget_fraction"]) - candidate_cap) > 1e-14:
        raise ValueError("Public cap changed from the purchased bank")
    if "pilot_fixed_local" not in paid["modes"]:
        raise ValueError("Online-only power banks are ineligible")
    weights, targets, details = [], [], []
    expected_M = np.zeros_like(bank.moment)
    for i, (X, b, local) in enumerate(zip(public.train, bank.clients, acq["plan"]["clients"])):
        N, p, alpha, lam = b["N"], b["p"], b["alpha"], b["power"]
        pilot = np.asarray(acq["pilot"]["all_paid_pilot_ids"][i], int)
        events = [e for e in paid["ledger"] if e["operation"] == "gold"
                  and e.get("phase") == "control_uniform_pilot" and e.get("client") == i]
        if (len(events) != 1 or events[0]["ids"] != pilot.tolist()
                or events[0]["new_ids"] != pilot.tolist()
                or len(pilot) != 16 or len(set(pilot)) != 16):
            raise ValueError("Initial paid uniform16 role is not authenticated")
        lookup = dict(zip(local["known_ids"], local["known_labels"]))
        if (not set(pilot) <= set(lookup)
                or events[0]["labels"] != [lookup[int(j)] for j in pilot]):
            raise ValueError("Pilot labels were not paid and retained in the frozen A bank")
        gamma, base, nominal = public_gamma(N, len(pilot), candidate_cap, multiplier)
        w = np.zeros(N); target = np.zeros((N, len(C)))
        A, R, S = b["A_ids"], b["R_ids"], b["S_ids"]
        w[A] += p / N
        target[A] += p / N * b["T_A"]
        if len(R):
            w[R] += p * alpha * (1 - lam) / len(R)
            target[R] += p * alpha / len(R) * (b["T_R"] - lam * b["F_R"])
        if len(S):
            w[S] += p * alpha * lam / len(S)
            target[S] += p * alpha * lam / len(S) * b["F_S"]
        current_M = target.T @ X
        Tp = C[:, np.asarray(events[0]["labels"], int)].T
        pilot_M = p / len(pilot) * Tp.T @ X[pilot]
        expected_M += (1 - gamma) * current_M + gamma * pilot_M
        w *= 1 - gamma; target *= 1 - gamma
        w[pilot] += gamma * p / len(pilot)
        target[pilot] += gamma * p / len(pilot) * Tp
        weights.append(w); targets.append(target)
        exact_pooling = (local["source"] == -1 and len(A) == len(pilot)
                         and set(A) == set(pilot) and len(A) + len(R) == nominal
                         and multiplier == 1.)
        if exact_pooling:
            union = np.r_[A, R]
            if not np.allclose(w[union], p / nominal, rtol=0, atol=1e-14):
                raise ArithmeticError("Exact no-extra-audit gold pooling recovery failed")
        details.append({"client": i, "original_N": N, "original_p": p,
                        "initial_pilot_ids": pilot.tolist(), "pilot_size": len(pilot),
                        "gamma": gamma, "gamma_pool_public_reference": base,
                        "multiplier": float(multiplier), "nominal_gold_equivalent_count": nominal,
                        "actual_retained_A_count": len(A), "actual_residual_count": len(R),
                        "actual_weak_count": len(S), "original_local_power": lam,
                        "source": local["source"], "exact_pooled_gold_endpoint": exact_pooling})
    op = _pack(public, C, weights, targets, details, public_L=bank.public_L,
        scope="Unconditional fixed-W original target for deterministic public gamma; original Gc alone is conditionally unbiased given paid past")
    if np.max(np.abs(expected_M - op.moment)) > 1e-11:
        raise ArithmeticError("Pilot mixture changed its affine moment")
    if multiplier == 0 and np.max(np.abs(op.moment - bank.moment)) > 1e-11:
        raise ArithmeticError("Gamma0 did not recover the original fixed-control operator")
    op.record.update(parent_operator="fixed_local_paired_control", multiplier=float(multiplier),
                     pooled_gold_identity_only_when_actual_endpoint_matches=True,
                     setup_cpu_seconds=time.process_time() - c0,
                     setup_wall_seconds=time.perf_counter() - w0)
    return op


def build_reference_operator(public, paid):
    """Repack saved gold/calibrated-paired references without changing targets."""
    c0, w0 = time.process_time(), time.perf_counter()
    reference = build_paired_bank(public, paid)
    moment = paid["acquisition"]["moment"]
    plan = moment["plan"]; C = np.asarray(plan["C"], float)
    streams = {(s["client"], s["source"]): s for s in moment["streams"]}
    weights, targets, details = [], [], []
    for i, (X, local) in enumerate(zip(public.train, plan["clients"])):
        p, N, alpha = local["p"], local["N"], local["alpha"]
        w = np.zeros(N); target = np.zeros((N, len(C)))
        A, yA = np.asarray(local["known_ids"], int), np.asarray(local["known_labels"], int)
        w[A] += p / N; target[A] += p / N * C[:, yA].T
        for s in local["sources"]:
            if not s["mass"]:
                continue
            obs = streams[i, s["source"]]
            ids, outcomes = np.asarray(obs["ids"], int), np.asarray(obs["outcomes"], int)
            Z = np.asarray(s["Z"], float)
            w[ids] += p * alpha * s["mass"] / len(ids)
            target[ids] += p * alpha / len(ids) * Z[:, outcomes].T
        weights.append(w); targets.append(target)
        details.append({"client": i, "original_N": N, "original_p": p,
                        "frozen_A_count": len(A), "gamma": 0.})
    op = _pack(public, C, weights, targets, details, public_L=reference.public_L,
        scope="Unchanged historical paired empirical operator; any original correction bias remains, with no new recycling theorem")
    if (np.max(np.abs(op.moment - reference.moment)) > 1e-11
            or abs(op.sample_L - reference.sample_L) > 1e-12):
        raise ArithmeticError("Historical paired reference changed")
    op.record.update(parent_operator="historical_calibrated_or_gold_paired",
                     setup_cpu_seconds=time.process_time() - c0,
                     setup_wall_seconds=time.perf_counter() - w0)
    return op


def build_online_reference(public, paid, C):
    """Unchanged standard probability-teacher Eq12 with batched probabilities."""
    c0, w0 = time.process_time(), time.perf_counter()
    bank, setup = reconstruct_paid_ppbank(public, paid, C)
    chunks, clients = [], []
    offset = 0
    for b in bank.clients:
        slices = []
        for X in (b.X_pilot, b.X_labeled, b.X_unlabeled):
            chunks.append(X); slices.append(slice(offset, offset + len(X))); offset += len(X)
        clients.append({"p": b.p, "N": b.n_total, "alpha": b.alpha,
                        "A": slices[0], "R": slices[1], "S": slices[2],
                        "T_A": b.T_pilot, "T_R": b.T_labeled,
                        "F_R": b.F_labeled, "F_S": b.F_unlabeled})
    record = {**setup, "parent_operator": "standard_probability_teacher_PPSSL",
              "execution": "One batched probability evaluation; original local residual and Eq12 arithmetic order",
              "setup_cpu_seconds": time.process_time() - c0,
              "setup_wall_seconds": time.perf_counter() - w0,
              "adaptive_reuse_unbiased_updates": False,
              "initial_pilot_recycling": False}
    return OnlineOperator(np.concatenate(chunks), tuple(clients),
        (len(C), public.train[0].shape[1]), setup["sampled_safe_L"], setup["original_public_L"], record)


def residual_gradient(W, op):
    pr = probabilities(W, op.X)
    residual = op.weights[:, None] * pr - op.targets
    result = np.zeros_like(W)
    for sl in op.client_slices:
        result += residual[sl].T @ op.X[sl]
    return result


def online_components(W, op):
    pr = probabilities(W, op.X)
    g, d = np.zeros_like(W), np.zeros_like(W)
    for b in op.clients:
        A, R, S = b["A"], b["R"], b["S"]
        na, nr, ns = A.stop - A.start, R.stop - R.start, S.stop - S.start
        if na:
            g += b["p"] * na / b["N"] * ((pr[A] - b["T_A"]).T @ op.X[A] / na)
        if b["alpha"] and nr:
            g += b["p"] * b["alpha"] * ((pr[R] - b["T_R"]).T @ op.X[R] / nr)
            if ns:
                d += b["p"] * b["alpha"] * (
                    (pr[S] - b["F_S"]).T @ op.X[S] / ns
                    - (pr[R] - b["F_R"]).T @ op.X[R] / nr)
    return g, d


def train_common(op, round_grid, *, inherited, replay_cpu_start, replay_wall_start):
    """Continuous replay setup/training/delivery clock; no obsolete fit charged."""
    tc, tw = time.process_time(), time.perf_counter()
    online = isinstance(op, OnlineOperator)
    W = np.zeros(op.shape if online else op.moment.shape)
    step, lam, sumsq = 1 / op.sample_L, 1., 0.
    models, records, history = {}, {}, [] if online else None
    I = len(op.clients) if online else len(op.client_slices)
    for t in range(1, max(round_grid) + 1):
        if online:
            g, d = online_components(W, op)
            grad = g + lam * d; used = lam
        else:
            grad = residual_gradient(W, op)
        W -= step * grad
        if online:
            derivative = 2 * float(np.sum(grad * d)); sumsq += derivative ** 2
            if sumsq > 0:
                lam = float(np.clip(lam - derivative / np.sqrt(2 * sumsq), 0., 1.))
            history.append((used, lam, derivative, sumsq))
        if not np.isfinite(W).all():
            raise FloatingPointError("Nonfinite replay model")
        if t not in round_grid:
            continue
        payload = np.asarray(W, np.float64).tobytes(order="C")
        models[t] = np.frombuffer(payload, np.float64).reshape(W.shape).copy()
        final_bytes = int(t * ((2 * I + 1) if online else (I + 1)) * W.size * 8)
        total_bytes = int(inherited["logical_bytes"] + op.record["logical_curvature_setup_bytes"] + final_bytes)
        nowc, noww = time.process_time(), time.perf_counter()
        records[t] = {"rounds": t, "step": step, "sample_L": op.sample_L,
            "public_L": op.public_L, "training_cpu_seconds": nowc - tc,
            "training_wall_seconds": noww - tw,
            "new_replay_process_seconds": nowc - replay_cpu_start,
            "new_replay_elapsed_seconds": noww - replay_wall_start,
            "complete_process_seconds": inherited["process_seconds"] + nowc - replay_cpu_start,
            "complete_elapsed_seconds": inherited["elapsed_seconds"] + noww - replay_wall_start,
            "complete_logical_bytes": total_bytes,
            "inherited_acquisition_logical_bytes": inherited["logical_bytes"],
            "curvature_setup_logical_bytes": op.record["logical_curvature_setup_bytes"],
            "final_training_logical_bytes": final_bytes,
            "checkpoint_delivery_in_training_clock": True,
            "output_packet_bytes": len(payload), "packet_already_in_last_broadcast": True,
            "last_used_gradient_norm": float(np.linalg.norm(grad)),
            "online_lambda": lam if online else None,
            "lambda_used_last_step": used if online else None}
    return models, records, history
