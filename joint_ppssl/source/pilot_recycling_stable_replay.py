"""Numerical-only revision: retain original local blocks for online PP-SSL.

The fixed-operator implementation is delegated unchanged to the frozen first
replay module.  Online Eq12 can amplify cross-block BLAS rounding, so its
probabilities use the original A/R/S shapes and original accumulation order.
"""
from __future__ import annotations
import time
import numpy as np
import pilot_recycling_replay as original
from federated_learning import probabilities


def build_online_reference(public, paid, C):
    op = original.build_online_reference(public, paid, C)
    op.record["execution"] = "Original local A/R/S probability blocks and centered residual/client accumulation order; repeated labeled probabilities reused exactly"
    op.record["numerical_revision"] = "Stable local blocks; scientific estimator, step, powers, data and tolerances unchanged"
    return op


def online_components(W, op):
    g, d = np.zeros_like(W), np.zeros_like(W)
    for b in op.clients:
        A, R, S = b["A"], b["R"], b["S"]
        na, nr, ns = A.stop - A.start, R.stop - R.start, S.stop - S.start
        if na:
            pa = probabilities(W, op.X[A])
            g += b["p"] * na / b["N"] * ((pa - b["T_A"]).T @ op.X[A] / na)
        if b["alpha"] and nr:
            pr = probabilities(W, op.X[R])
            g += b["p"] * b["alpha"] * ((pr - b["T_R"]).T @ op.X[R] / nr)
            if ns:
                ps = probabilities(W, op.X[S])
                d += b["p"] * b["alpha"] * (
                    (ps - b["F_S"]).T @ op.X[S] / ns
                    - (pr - b["F_R"]).T @ op.X[R] / nr)
    return g, d


def train_common(op, round_grid, *, inherited, replay_cpu_start, replay_wall_start):
    if not isinstance(op, original.OnlineOperator):
        return original.train_common(op, round_grid, inherited=inherited,
                                     replay_cpu_start=replay_cpu_start, replay_wall_start=replay_wall_start)
    tc, tw = time.process_time(), time.perf_counter()
    W = np.zeros(op.shape); step, lam, sumsq = 1 / op.sample_L, 1., 0.
    models, records, history = {}, {}, []
    I = len(op.clients)
    for t in range(1, max(round_grid) + 1):
        g, d = online_components(W, op)
        grad = g + lam * d; used = lam
        W -= step * grad
        derivative = 2 * float(np.sum(grad * d)); sumsq += derivative ** 2
        if sumsq > 0:
            lam = float(np.clip(lam - derivative / np.sqrt(2 * sumsq), 0., 1.))
        history.append((used, lam, derivative, sumsq))
        if not np.isfinite(W).all(): raise FloatingPointError("Nonfinite stable PP-SSL model")
        if t not in round_grid: continue
        payload = np.asarray(W, np.float64).tobytes(order="C")
        models[t] = np.frombuffer(payload, np.float64).reshape(W.shape).copy()
        final_bytes = int(t * (2 * I + 1) * W.size * 8)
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
            "online_lambda": lam, "lambda_used_last_step": used,
            "stable_original_local_probability_blocks": True}
    return models, records, history
