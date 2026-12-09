#!/usr/bin/env python3
"""Verify the masked-label theorem without fitting or empirical simulation.

The analytic proof establishes all-parameter statements. This script checks
rational posterior identities and independently optimizes full ordered
history-flow LPs on the cases frozen in frozen_verification_protocol.json.
"""

from __future__ import annotations

import csv
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "frozen_verification_protocol.json"
TOL = 1e-8


def parity(xs):
    return sum(xs) % 2


def worlds(m):
    out = []
    for y in (0, 1):
        for h in itertools.product((0, 1), repeat=m - 1):
            z = h + (y ^ parity(h),)
            out.append((y, h, z))
    assert len({w[2] for w in out}) == 2**m
    assert all(parity(z) == y for y, _, z in out)
    return out


def full_risk(eta):
    bias = F(1)
    for e in eta:
        bias *= 1 - 2 * e
    return (1 - bias) / 2


def likelihood(z, pattern, eta):
    p = F(1)
    for j, o in enumerate(pattern):
        if o >= 0:
            p *= (1 - eta[j]) if o == z[j] else eta[j]
    return p


def exact_posterior_checks(eta):
    m = len(eta)
    ww = worlds(m)
    r = full_risk(eta)
    patterns = list(itertools.product((-1, 0, 1), repeat=m))
    for obs in patterns:
        target_mass = [F(0), F(0)]
        for y, _, z in ww:
            target_mass[y] += likelihood(z, obs, eta)
        risk = min(target_mass) / sum(target_mass)
        expected = F(1, 2) if -1 in obs else r
        assert risk == expected, (eta, obs, risk, expected)
    errors = []
    for y, _, z in ww:
        risk = sum(
            (likelihood(z, obs, eta)
             for obs in itertools.product((0, 1), repeat=m)
             if parity(obs) != y),
            F(0),
        )
        assert risk == r
        errors.append(risk)
    return {
        "worlds": len(ww),
        "partial_response_patterns": len(patterns),
        "full_risk_fraction": str(r),
        "worldwise_parity_errors_fraction": [str(v) for v in errors],
    }


def constructive_frontier(delta, eta, costs, gold):
    r = full_risk(eta)
    c = sum(costs, F(0))
    if c < gold * (1 - 2 * r):
        if delta <= r:
            q = (F(0), delta / r, 1 - delta / r)
        else:
            qf = (F(1, 2) - delta) / (F(1, 2) - r)
            q = (1 - qf, qf, F(0))
    else:
        q = (2 * delta, F(0), 1 - 2 * delta)
    assert min(q) >= 0 and sum(q) == 1
    value = c * q[1] + gold * q[2]
    # Each component's error is identical across worlds; verify separately.
    for _ in worlds(len(eta)):
        assert q[0] / 2 + r * q[1] == delta
    return value, q


class FullHistoryLP:
    """All ordered weak histories; exact query is a terminal perfect action.

    Stopping immediately after exact Y is without loss for positive costs.
    The LP otherwise retains every order, response-dependent stopping rule
    and decision to query gold, including gold after any weak history.
    """

    def __init__(self, eta):
        self.m = len(eta)
        self.eta = eta
        self.ww = worlds(self.m)
        z = np.asarray([w[2] for w in self.ww], dtype=int)
        targets = np.asarray([w[0] for w in self.ww], dtype=int)
        kinds, avg_likelihood, error_cols = [], [], []
        rows, cols, vals = [], [], []
        rhs = []

        def add_action(kind, law):
            a = len(kinds)
            kinds.append(kind)
            avg_likelihood.append(float(np.mean(law)))
            if kind == self.m + 1:  # report target zero
                error_cols.append(law * (targets == 1))
            elif kind == self.m + 2:  # report target one
                error_cols.append(law * (targets == 0))
            else:
                error_cols.append(np.zeros(len(self.ww)))
            return a

        def visit(used, law, parent):
            row = len(rhs)
            rhs.append(1.0 if parent is None else 0.0)
            outgoing = [
                add_action(self.m + 1, law),
                add_action(self.m + 2, law),
                add_action(self.m, law),  # exact target query, then stop
            ]
            pending = []
            for j in range(self.m):
                if j not in used:
                    a = add_action(j, law)
                    outgoing.append(a)
                    pending.append((j, a))
            for a in outgoing:
                rows.append(row)
                cols.append(a)
                vals.append(1.0)
            if parent is not None:
                rows.append(row)
                cols.append(parent)
                vals.append(-1.0)
            for j, a in pending:
                for obs in (0, 1):
                    p = np.where(z[:, j] == obs, 1 - float(eta[j]), float(eta[j]))
                    visit(used | {j}, law * p, a)

        visit(set(), np.ones(len(self.ww)), None)
        self.kind = np.asarray(kinds)
        self.avg_likelihood = np.asarray(avg_likelihood)
        self.error = np.asarray(error_cols).T
        self.flow = coo_matrix(
            (vals, (rows, cols)), shape=(len(rhs), len(kinds))
        ).tocsr()
        self.rhs = np.asarray(rhs)

    def solve(self, delta, costs, gold):
        tariffs = np.asarray([float(c) for c in costs] + [float(gold), 0.0, 0.0])
        objective = tariffs[self.kind] * self.avg_likelihood
        t0 = time.perf_counter()
        result = linprog(
            objective,
            A_ub=self.error,
            b_ub=np.full(len(self.ww), float(delta)),
            A_eq=self.flow,
            b_eq=self.rhs,
            bounds=(0.0, None),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9,
                     "dual_feasibility_tolerance": 1e-9},
        )
        elapsed = time.perf_counter() - t0
        assert result.success, result.message
        x = result.x
        actual_errors = self.error @ x
        flow_residual = float(np.max(np.abs(self.flow @ x - self.rhs)))
        error_excess = float(max(0.0, np.max(actual_errors) - float(delta)))
        nonnegative_violation = float(max(0.0, -np.min(x)))
        assert max(flow_residual, error_excess, nonnegative_violation) <= TOL
        gold_probability = float(np.dot(
            self.avg_likelihood * (self.kind == self.m), x
        ))
        floor = max(0.0, 1.0 - float(delta / full_risk(self.eta)))
        assert gold_probability + TOL >= floor
        return {
            "lp_value": float(result.fun),
            "lp_gold_probability": gold_probability,
            "gold_probability_floor": floor,
            "maximum_world_error": float(np.max(actual_errors)),
            "flow_residual": flow_residual,
            "error_excess": error_excess,
            "nonnegative_violation": nonnegative_violation,
            "history_nodes": int(self.flow.shape[0]),
            "realization_variables": int(self.flow.shape[1]),
            "world_error_constraints": len(self.ww),
            "solve_seconds": elapsed,
        }


def pairwise_relaxation_checks(eta, delta):
    ww = worlds(len(eta))
    patterns = list(itertools.product((-1, 0, 1), repeat=len(eta)))
    laws = [[likelihood(z, obs, eta) for obs in patterns] for _, _, z in ww]
    rhs_kl = (1 - 2 * float(delta)) * math.log(float((1 - delta) / delta))
    rhs_tv = 1 - 2 * float(delta)
    kl_slacks, tv_slacks, betas = [], [], []
    for i, (yi, _, zi) in enumerate(ww):
        for j in range(i + 1, len(ww)):
            yj, _, zj = ww[j]
            if yi == yj:
                continue
            different = [k for k in range(len(eta)) if zi[k] != zj[k]]
            assert different
            d = sum((1 - 2 * float(eta[k])) *
                    math.log(float((1 - eta[k]) / eta[k])) for k in different)
            v = sum(1 - 2 * float(eta[k]) for k in different)
            beta = min(min(a, b) / (a + b) for a, b in zip(laws[i], laws[j]))
            assert beta > 0 and beta <= delta
            assert d + TOL >= rhs_kl and v + TOL >= rhs_tv
            kl_slacks.append(d - rhs_kl)
            tv_slacks.append(v - rhs_tv)
            betas.append(beta)
    return {
        "target_separated_unordered_pairs": len(betas),
        "minimum_KL_slack": min(kl_slacks),
        "minimum_TV_slack": min(tv_slacks),
        "minimum_pair_floor_beta_fraction": str(min(betas)),
        "maximum_pair_floor_beta_fraction": str(max(betas)),
        "positive_pair_floors_require_gold": False,
        "all_weak_zero_gold_vector_feasible_for_declared_relaxation": True,
    }


def write_csv(path, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    spec_bytes = SPEC_PATH.read_bytes()
    spec = json.loads(spec_bytes)
    assert spec["frozen_before_execution"] is True
    assert spec["objective_and_feasibility_tolerance"] == TOL
    output = HERE / "results"
    output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    posterior_records = []
    frontier_rows = []
    all_lp_records = []

    for case in spec["frontier_cases"]:
        eta = list(map(F, case["eta"]))
        gold = F(case["gold"])
        relative = list(map(F, case["relative_cost"]))
        r = full_risk(eta)
        posterior_records.append({"name": case["name"], **exact_posterior_checks(eta)})
        history_lp = FullHistoryLP(eta)
        deltas = [F(0), r / 2, r, (r + F(1, 2)) / 2, F(1, 2)]
        for multiplier in map(F, spec["total_weak_cost_multipliers_of_gold_times_one_minus_two_r"]):
            total = multiplier * gold * (1 - 2 * r)
            costs = [total * w / sum(relative) for w in relative]
            for delta in deltas:
                expected, q = constructive_frontier(delta, eta, costs, gold)
                result = history_lp.solve(delta, costs, gold)
                gap = abs(float(expected) - result["lp_value"])
                assert gap <= TOL, (case["name"], multiplier, delta, expected, result)
                row = {
                    "name": case["name"], "m": len(eta),
                    "cost_threshold_multiplier_fraction": str(multiplier),
                    "total_weak_cost_fraction": str(total), "delta_fraction": str(delta),
                    "full_risk_fraction": str(r), "formula_value_fraction": str(expected),
                    "formula_value": float(expected),
                    "mixture_guess_fraction": str(q[0]),
                    "mixture_full_weak_fraction": str(q[1]),
                    "mixture_gold_fraction": str(q[2]),
                    "absolute_objective_gap": gap, **result,
                }
                frontier_rows.append(row)
                all_lp_records.append(row)
        print(f"Verified frontier: {case['name']}, {history_lp.flow.shape[0]} ordered histories", flush=True)

    gap_spec = spec["fixed_confidence_cases"]
    gap_rows, pair_records = [], []
    for m in gap_spec["m"]:
        eta = [F(gap_spec["each_eta"])] * m
        delta = F(gap_spec["delta"])
        gold = F(gap_spec["gold"])
        assert max(eta) <= delta < full_risk(eta)
        posterior_records.append({"name": f"fixed_confidence_m{m}", **exact_posterior_checks(eta)})
        pair_record = {"m": m, **pairwise_relaxation_checks(eta, delta)}
        pair_records.append(pair_record)
        history_lp = FullHistoryLP(eta)
        for total in map(F, gap_spec["total_weak_cost"]):
            costs = [total / m] * m
            expected, q = constructive_frontier(delta, eta, costs, gold)
            result = history_lp.solve(delta, costs, gold)
            objective_gap = abs(float(expected) - result["lp_value"])
            assert objective_gap <= TOL
            row = {
                "m": m, "delta_fraction": str(delta),
                "each_noise_fraction": str(eta[0]),
                "full_risk_fraction": str(full_risk(eta)),
                "total_weak_cost_fraction": str(total),
                "optimal_value_fraction": str(expected), "optimal_value": float(expected),
                "pairwise_relaxation_feasible_cost": float(total),
                "multiplicative_gap_lower_bound": float(expected / total),
                "optimal_gold_probability_fraction": str(q[2]),
                "absolute_objective_gap": objective_gap, **result,
            }
            gap_rows.append(row)
            all_lp_records.append(row)
        print(f"Verified fixed-confidence separation: m={m}, all target-separated pairs", flush=True)

    illustrative_rows = []
    illustration = spec["illustrative_frontier"]
    m = illustration["m"]
    eta = [F(illustration["each_eta"])] * m
    delta = F(illustration["delta"])
    gold = F(illustration["gold"])
    history_lp = FullHistoryLP(eta)
    for total in map(F, illustration["total_weak_cost"]):
        costs = [total / m] * m
        expected, q = constructive_frontier(delta, eta, costs, gold)
        result = history_lp.solve(delta, costs, gold)
        objective_gap = abs(float(expected) - result["lp_value"])
        assert objective_gap <= TOL
        row = {
            "m": m, "delta_fraction": str(delta),
            "each_noise_fraction": str(eta[0]),
            "total_weak_cost_fraction": str(total), "total_weak_cost": float(total),
            "optimal_value_fraction": str(expected), "optimal_value": float(expected),
            "all_weak_relaxation_feasible_cost": float(total),
            "gold_guess_feasible_cost": float(gold * (1 - 2 * delta)),
            "mixture_guess_fraction": str(q[0]),
            "mixture_full_weak_fraction": str(q[1]),
            "mixture_gold_fraction": str(q[2]),
            "absolute_objective_gap": objective_gap, **result,
        }
        illustrative_rows.append(row)
        all_lp_records.append(row)

    write_csv(output / "frontier_lp_checks.csv", frontier_rows)
    write_csv(output / "fixed_confidence_separation.csv", gap_rows)
    write_csv(output / "illustrative_frontier.csv", illustrative_rows)
    summary = {
        "status": "all_frozen_checks_passed",
        "protocol_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "frontier_LP_instances": len(frontier_rows),
        "fixed_confidence_LP_instances": len(gap_rows),
        "illustrative_frontier_LP_instances": len(illustrative_rows),
        "total_LP_instances": len(all_lp_records),
        "maximum_absolute_objective_gap": max(v["absolute_objective_gap"] for v in all_lp_records),
        "maximum_flow_residual": max(v["flow_residual"] for v in all_lp_records),
        "maximum_worldwise_error_excess": max(v["error_excess"] for v in all_lp_records),
        "maximum_nonnegative_violation": max(v["nonnegative_violation"] for v in all_lp_records),
        "largest_ordered_history_nodes": max(v["history_nodes"] for v in all_lp_records),
        "largest_realization_variables": max(v["realization_variables"] for v in all_lp_records),
        "largest_world_error_constraints": max(v["world_error_constraints"] for v in all_lp_records),
        "exact_posterior_checks": posterior_records,
        "pairwise_relaxation_checks": pair_records,
        "elapsed_seconds": time.perf_counter() - t0,
        "interpretation": "Finite mathematical verification only. No empirical generalization, scalability, or historical novelty follows from passing these checks.",
    }
    (output / "verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("exact_posterior_checks", "pairwise_relaxation_checks")}, indent=2))


if __name__ == "__main__":
    main()
