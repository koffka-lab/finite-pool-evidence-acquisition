"""Paired empirical prediction gradients from already purchased evidence.

This is a separate development diagnostic. The saved corrected label moment is
unchanged, but H(W) is estimated on the same frozen source index samples.
Consequently the old exact-H, uniform-in-W cached-moment certificate is NOT a
certificate for the new gradient. Conditional fixed-W mean identities remain
valid, with the saved correction-bias qualification.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from federated_learning import probabilities


@dataclass(frozen=True)
class PairedBank:
    X: np.ndarray
    weights: np.ndarray
    moment: np.ndarray
    public_gram: np.ndarray
    sample_gram: np.ndarray
    public_L: float
    sample_L: float
    n_clients: int
    record: dict
    setup_cpu_seconds: float
    setup_wall_seconds: float


def build_paired_bank(public, paid_record):
    """Read paid outcomes/public X only; no provider or evaluator labels accepted."""
    cpu0, wall0 = time.process_time(), time.perf_counter()
    acquired = paid_record["acquisition"]["moment"]
    plan = acquired["plan"]
    C = np.asarray(plan["C"], float)
    p = np.asarray(plan["p"], float)
    if not np.array_equal(p, public.weights):
        raise ValueError("Original client weights changed")
    r, d = C.shape[0], public.train[0].shape[1]
    M = np.zeros((r, d))
    streams = {}
    for stream in acquired["streams"]:
        key = (int(stream["client"]), int(stream["source"]))
        if key in streams:
            raise ValueError("Ambiguous duplicate stream identifier")
        streams[key] = stream
    xs, ws, rows = [], [], []
    any_signed = False
    for i, (X, local) in enumerate(zip(public.train, plan["clients"])):
        if local["client"] != i or local["N"] != len(X) or local["p"] != p[i]:
            raise ValueError("Original client/pool identity changed")
        N = len(X)
        known = np.asarray(local["known_ids"], int)
        labels = np.asarray(local["known_labels"], int)
        remaining = set(map(int, local["remaining_ids"]))
        if (len(known) != len(labels) or set(known) & remaining
                or set(known) | remaining != set(range(N))):
            raise ValueError("Frozen paid/remaining partition is invalid")
        alpha = len(remaining) / N
        if abs(alpha - local["alpha"]) > 1e-14:
            raise ValueError("Original remaining-population mass changed")
        weight = np.zeros(N)
        if len(known):
            weight[known] += p[i] / N
            M += p[i] / N * C[:, labels] @ X[known]
        source_rows = []
        total_mass = 0.
        for source in local["sources"]:
            a, q, n = int(source["source"]), float(source["mass"]), int(source["count"])
            if q < 0 or not np.isfinite(q):
                raise ValueError("Nonnegative prediction mass required")
            if q == 0:
                if n != 0:
                    raise ValueError("Inactive stream must not consume a sample")
                continue
            stream = streams[(i, a)]
            ids = np.asarray(stream["ids"], int)
            outcomes = np.asarray(stream["outcomes"], int)
            Z = np.asarray(source["Z"], float)
            if (n != len(ids) or n != len(outcomes) or n < 1
                    or len(set(ids)) != n or not set(ids) <= remaining
                    or Z.shape[0] != r
                    or np.max(np.abs(Z.sum(axis=0) - q)) > 1e-10):
                raise ValueError("Invalid frozen correction/source sample")
            weight[ids] += p[i] * alpha * q / n
            M += p[i] * alpha / n * Z[:, outcomes] @ X[ids]
            any_signed |= bool(np.any(Z < -1e-12))
            total_mass += q
            source_rows.append({
                "source": a, "mass": q, "count": n, "ids": ids.tolist(),
                "prediction_weight_per_case": p[i] * alpha * q / n})
        if remaining and abs(total_mass - 1.) > 1e-10:
            raise ValueError("Production masses do not preserve the remaining pool")
        if abs(weight.sum() - p[i]) > 1e-10:
            raise ValueError("Client prediction weights do not sum to original p_i")
        active = np.flatnonzero(weight > 0)
        xs.append(X[active])
        ws.append(weight[active])
        rows.append({
            "client": i, "original_weight": float(p[i]), "original_N": N,
            "frozen_known_ids": known.tolist(), "alpha": alpha,
            "sources": source_rows, "active_ids": active.tolist(),
            "prediction_case_weights": weight[active].tolist(),
            "retained_contribution_weight_per_case": p[i] / N,
        })
    stacked_X, weights = np.concatenate(xs), np.concatenate(ws)
    saved = np.asarray(acquired["label_moment"], float)
    error = float(np.max(np.abs(M - saved)))
    if error > 1e-11:
        raise ArithmeticError("Paid-outcome reconstruction changed the label moment")
    if abs(weights.sum() - 1.) > 1e-10 or np.any(weights < 0):
        raise ArithmeticError("Global prediction weights are not a probability measure")
    # Use the saved moment exactly after independently checking its reconstruction.
    M = saved.copy()
    mass_residual = float(np.max(np.abs(M.sum(axis=0) - weights @ stacked_X)))
    if mass_residual > 1e-10:
        raise ArithmeticError("Paired prediction/label affine mass mismatch")
    Gp = sum(pi * X.T @ X / len(X) for pi, X in zip(p, public.train))
    Gs = stacked_X.T @ (weights[:, None] * stacked_X)
    Lp, Ls = float(.5 * np.linalg.eigvalsh(Gp)[-1]), float(.5 * np.linalg.eigvalsh(Gs)[-1])
    if min(Lp, Ls) <= 0 or not np.isfinite([Lp, Ls]).all():
        raise ValueError("Positive finite public and sampled smoothness required")
    if abs(Lp - paid_record["summaries"][0]["public_L"]) > 1e-12:
        raise ArithmeticError("Public smoothness changed from the purchased-bank study")
    record = {
        "clients": rows, "original_p": p.tolist(), "prediction_weight_sum": float(weights.sum()),
        "reconstructed_label_moment_max_error": error,
        "paired_affine_mass_residual": mass_residual,
        "public_L": Lp, "sample_L": Ls, "sample_to_public_L_ratio": Ls / Lp,
        "sampled_rows_after_duplicate_aggregation": len(weights),
        "has_signed_corrected_targets": any_signed,
        "pure_gold_empirical_objective": not any_signed and all(
            int(s["source"]) == -1 for c in plan["clients"] for s in c["sources"]),
        "fixed_W_identity": (
            "Conditional on the frozen calibration plan, E[H_pair(W)]=H_original(W) "
            "for each fixed W. Corrected label bias is the same as in the saved plan."),
        "adaptive_reuse_unbiased_update_claim": False,
        "old_exact_H_uniform_moment_certificate_applies_to_new_gradient": False,
        "sample_step_scope": (
            "1/L_sample is justified for this fixed convex empirical surrogate. "
            "Signed corrections do not guarantee a finite minimum."),
        "saved_label_moment_bias_bound": acquired["bias_bound"],
        "saved_label_moment_radius_diagnostic_only": acquired["radius"],
    }
    return PairedBank(
        stacked_X, weights, M, Gp, Gs, Lp, Ls, len(p), record,
        time.process_time() - cpu0, time.perf_counter() - wall0)


def paired_gradient(W, bank):
    return (probabilities(W, bank.X) * bank.weights[:, None]).T @ bank.X - bank.moment


def sampled_objective(W, bank):
    logits = bank.X @ W.T
    largest = logits.max(axis=1)
    logden = largest + np.log(np.exp(logits - largest[:, None]).sum(axis=1))
    return float(bank.weights @ logden - np.sum(W * bank.moment))


def train_paired_trajectory(bank, *, round_grid, step_rule):
    if step_rule not in ("public_L", "sample_L"):
        raise ValueError("Step rule must be predeclared")
    cpu0, wall0 = time.process_time(), time.perf_counter()
    step = 1 / (bank.public_L if step_rule == "public_L" else bank.sample_L)
    W = np.zeros_like(bank.moment)
    checkpoints, timing = {}, {}
    for t in range(1, max(round_grid) + 1):
        grad = paired_gradient(W, bank)
        W -= step * grad
        if not np.isfinite(W).all():
            raise FloatingPointError("Nonfinite paired empirical model")
        if t in round_grid:
            checkpoints[t] = W.copy()
            timing[t] = {
                "rounds": t, "step_rule": step_rule, "step": step,
                "step_times_sample_L": step * bank.sample_L,
                "step_at_most_one_over_sample_L": step * bank.sample_L <= 1. + 1e-12,
                "last_used_gradient_norm": float(np.linalg.norm(grad)),
                "training_cpu_seconds": time.process_time() - cpu0,
                "training_wall_seconds": time.perf_counter() - wall0,
                "logical_training_bytes": int(
                    (t * (bank.n_clients + 1) + bank.n_clients) * W.size * 8),
            }
    return checkpoints, timing
