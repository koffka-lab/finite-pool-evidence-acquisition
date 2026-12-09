"""Synthetic finite-world task-moment acquisition: exact finite-tree LP and bounds.

Research prototype, not a fitted benchmark method or a novelty claim. All data
are specified finite toy worlds. The scalar target restriction makes interval
stopping regions exact. No original or fresh OpenRCA input is imported.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import pathlib
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/kais_taskmoment_query_complexity_prototype_20261208"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def gold(case, cost):
    return {"id": f"gold_{case}", "kind": "gold", "case": case,
            "cost": cost, "cap": 1, "requires_gold": []}


def weak(case, cost=1, error=0.1, requires_gold=(), calibration=False):
    return {"id": f"{'audit' if calibration else 'weak'}_{case}",
            "kind": "weak", "case": case, "cost": cost, "cap": 1,
            "requires_gold": list(requires_gold), "error": error,
            "calibration": calibration}


def make_config(name, n_cases, weights, *, hidden_flip=False, epsilon=0.0,
                delta=0.1, actions=None, budget=None, cached_gold=None):
    cached_gold = cached_gold or {}
    worlds = []
    for y in itertools.product([0, 1], repeat=n_cases):
        if any(y[int(j)] != k for j, k in cached_gold.items()):
            continue
        for h in ([0, 1] if hidden_flip else [0]):
            worlds.append({"id": "y" + "".join(map(str, y)) + f"_h{h}",
                           "labels": list(y), "channel_flip": h,
                           "target": float(np.dot(weights, y))})
    assert worlds
    actions = actions or [gold(j, 10) for j in range(n_cases)]
    return {"name": name, "synthetic_only": True, "n_cases": n_cases,
            "target": "scalar fixed weighted label moment", "weights": weights,
            "epsilon": epsilon, "delta": delta,
            "worlds": worlds, "prior": [1 / len(worlds)] * len(worlds),
            "actions": actions, "budget": budget or sum(a["cost"] * a["cap"] for a in actions),
            "horizon": sum(a["cap"] for a in actions),
            "cached_gold": {str(k): int(v) for k, v in cached_gold.items()},
            "cached_cost_already_paid": sum(a["cost"] for a in actions
                                            if a["kind"] == "gold" and str(a["case"]) in cached_gold),
            "prerequisite_scope": "Only the explicit synthetic audit interface may require a purchased gold reference; ordinary weak queries remain legal before gold.",
            "initial_state_scope": "Conditional continuation problem from deterministic cached gold facts; no claim that a random confidence event automatically gives conditional validity."}


def configuration_roster():
    ordinary = [gold(0, 10), gold(1, 10), weak(0), weak(1)]
    return [
        make_config("one_binary_gold", 1, [1.0], actions=[gold(0, 10)]),
        make_config("one_binary_known_weak", 1, [1.0],
                    actions=[gold(0, 10), weak(0, error=0.2)]),
        make_config("two_case_unknown_channel_exact", 2, [0.7, 0.3],
                    hidden_flip=True, actions=ordinary),
        make_config("two_case_unknown_channel_approximate", 2, [0.7, 0.3],
                    hidden_flip=True, epsilon=0.2, actions=ordinary),
        make_config("two_case_cached_gold_continuation", 2, [0.7, 0.3],
                    hidden_flip=True, actions=ordinary, cached_gold={"0": 0}),
        make_config("paid_reference_audit_interface", 2, [0.0, 1.0],
                    hidden_flip=True,
                    actions=[gold(0, 2), gold(1, 10),
                             weak(0, requires_gold=[0], calibration=True), weak(1)]),
        make_config("three_case_gold_approximate", 3, [0.5, 0.3, 0.2],
                    epsilon=0.11, actions=[gold(j, 10) for j in range(3)]),
    ]


def scalar_decisions(targets, epsilon):
    """All maximal epsilon-interval coverage sets, exact for finite scalar targets.

    Move any useful interval until its left endpoint is its smallest covered
    target. This never loses a covered target. Thus centres v+epsilon suffice.
    Dominated coverage sets cannot improve errors or cost and are removed.
    """
    targets = np.asarray(targets, dtype=float)
    tol = 64 * np.finfo(float).eps * max(1.0, float(abs(targets).max()), epsilon)
    by_mask = {}
    for value in sorted(set(targets.tolist())):
        centre = value + epsilon
        mask = tuple((abs(targets - centre) <= epsilon + tol).tolist())
        by_mask.setdefault(mask, centre)
    masks = list(by_mask)
    keep = [m for m in masks if not any(m != q and all(not a or b for a, b in zip(m, q)) for q in masks)]
    return [{"id": f"decision_{j}", "centre": by_mask[m], "correct": list(m)}
            for j, m in enumerate(keep)]


def outcome_probabilities(config, action):
    worlds = config["worlds"]
    if action["kind"] == "gold":
        bit = np.array([w["labels"][action["case"]] for w in worlds])
        return np.c_[bit == 0, bit == 1].astype(float)
    if action.get("calibration"):
        bit = np.array([w["channel_flip"] for w in worlds])
    else:
        bit = np.array([w["labels"][action["case"]] ^ w["channel_flip"] for w in worlds])
    error = action["error"]
    return np.c_[np.where(bit == 0, 1 - error, error),
                 np.where(bit == 1, 1 - error, error)]


@dataclass
class Node:
    index: int
    parent_action_variable: int | None
    history: tuple
    counts: tuple
    cached: frozenset
    spent: int
    likelihood: np.ndarray
    variables: list


def build_tree(config, control):
    actions = config["actions"]
    allowed = [j for j, a in enumerate(actions)
               if control == "mixed" or (control == "gold_only" and a["kind"] == "gold")
               or (control == "weak_only" and a["kind"] == "weak")]
    probs = [outcome_probabilities(config, a) for a in actions]
    targets = [w["target"] for w in config["worlds"]]
    decisions = scalar_decisions(targets, config["epsilon"])
    n_worlds = len(targets)
    nodes, variables = [], []
    initial_cached = frozenset(map(int, config["cached_gold"]))

    def visit(parent, history, counts, cached, spent, likelihood):
        node = Node(len(nodes), parent, history, counts, cached, spent, likelihood, [])
        nodes.append(node)
        support = likelihood > 0
        safe_decisions = [d for d in decisions if all(not s or c for s, c in zip(support, d["correct"]))]
        for decision in (safe_decisions[:1] if safe_decisions else decisions):
            index = len(variables)
            variables.append({"node": node.index, "kind": "stop", "decision": decision})
            node.variables.append(index)
        if safe_decisions or len(history) >= config["horizon"]:
            return
        for j in allowed:
            action = actions[j]
            if counts[j] >= action["cap"] or spent + action["cost"] > config["budget"]:
                continue
            if action["kind"] == "gold" and action["case"] in cached:
                continue
            if not set(action["requires_gold"]).issubset(cached):
                continue
            index = len(variables)
            variables.append({"node": node.index, "kind": "query", "action_index": j})
            node.variables.append(index)
            next_counts = list(counts)
            next_counts[j] += 1
            next_cached = cached | {action["case"]} if action["kind"] == "gold" else cached
            for outcome in range(probs[j].shape[1]):
                new_likelihood = likelihood * probs[j][:, outcome]
                if np.any(new_likelihood > 0):
                    visit(index, history + ((action["id"], outcome),), tuple(next_counts),
                          frozenset(next_cached), spent + action["cost"], new_likelihood)

    visit(None, (), tuple(0 for _ in actions), initial_cached, 0, np.ones(n_worlds))
    return nodes, variables, decisions, probs


def solve_exact(config, control):
    started = time.perf_counter()
    nodes, variables, decisions, _ = build_tree(config, control)
    m, v = len(config["worlds"]), len(variables)
    prior = np.asarray(config["prior"])
    eq_rows, eq_cols, eq_data = [], [], []
    risk_rows, risk_cols, risk_data = [], [], []
    costs = np.zeros(v)
    world_costs = np.zeros((m, v))
    for node in nodes:
        for j in node.variables:
            eq_rows.append(node.index); eq_cols.append(j); eq_data.append(1.0)
            item = variables[j]
            if item["kind"] == "query":
                cost = config["actions"][item["action_index"]]["cost"]
                world_costs[:, j] = node.likelihood * cost
                costs[j] = np.dot(prior, world_costs[:, j])
            else:
                wrong = ~np.asarray(item["decision"]["correct"], bool)
                for k in np.flatnonzero(wrong & (node.likelihood > 0)):
                    risk_rows.append(int(k)); risk_cols.append(j); risk_data.append(node.likelihood[k])
        if node.parent_action_variable is not None:
            eq_rows.append(node.index); eq_cols.append(node.parent_action_variable); eq_data.append(-1.0)
    aeq = coo_matrix((eq_data, (eq_rows, eq_cols)), shape=(len(nodes), v)).tocsr()
    beq = np.zeros(len(nodes)); beq[0] = 1.0
    risk = coo_matrix((risk_data, (risk_rows, risk_cols)), shape=(m, v)).tocsr()
    delta = np.full(m, config["delta"])
    result = linprog(costs, A_ub=risk, b_ub=delta, A_eq=aeq, b_eq=beq,
                     bounds=(0, None), method="highs")
    record = {"control": control, "status": result.message, "status_code": result.status,
              "success": bool(result.success), "nodes": len(nodes), "variables": v,
              "branch_budget": config["budget"], "branch_horizon": config["horizon"],
              "decision_centres": decisions, "elapsed_seconds": time.perf_counter() - started}
    if not result.success:
        assert result.status == 2, record
        record["interpretation"] = "Infeasible under the declared finite actions, conditional worlds, and per-world error requirements."
        return record
    x = result.x
    terminal_probability = np.zeros(m)
    expected_counts = np.zeros((m, len(config["actions"])))
    active = []
    for j in np.flatnonzero(x > 1e-11):
        item = variables[j]
        node = nodes[item["node"]]
        entry = {"variable": int(j), "node": node.index, "history": node.history,
                 "spent_before": node.spent, "realization_weight": float(x[j]),
                 "kind": item["kind"]}
        reach_weight = float(sum(x[k] for k in node.variables))
        entry["conditional_policy_probability"] = float(x[j] / reach_weight)
        if item["kind"] == "query":
            a = item["action_index"]
            expected_counts[:, a] += node.likelihood * x[j]
            entry["action"] = config["actions"][a]["id"]
        else:
            terminal_probability += node.likelihood * x[j]
            entry["centre"] = item["decision"]["centre"]
        active.append(entry)
    flow_residual = float(np.max(abs(aeq @ x - beq)))
    errors = risk @ x
    reduced_cost = costs - aeq.T @ result.eqlin.marginals - risk.T @ result.ineqlin.marginals
    dual_value = float(beq @ result.eqlin.marginals + delta @ result.ineqlin.marginals)
    assert flow_residual < 1e-7
    assert max(abs(terminal_probability - 1)) < 1e-7
    assert max(errors - delta) < 1e-7
    assert min(reduced_cost) > -1e-7
    assert abs(dual_value - result.fun) < 1e-7
    record.update({"expected_incremental_cost": float(result.fun),
                   "expected_total_including_fixed_cache": float(result.fun + config["cached_cost_already_paid"]),
                   "world_costs": (world_costs @ x).tolist(), "world_errors": errors.tolist(),
                   "world_terminal_probabilities": terminal_probability.tolist(),
                   "world_expected_action_counts": expected_counts.tolist(),
                   "common_flow_max_residual": flow_residual,
                   "dual_expected_cost": dual_value,
                   "dual_reduced_cost_min": float(min(reduced_cost)),
                   "dual_risk_multipliers": result.ineqlin.marginals.tolist(),
                   "active_policy": active,
                   "optimality_scope": "Numerically solved exact finite-tree LP over all randomized common policies in this finite action model and all real scalar decisions (maximal interval regions)."})
    return record


def kl(p, q):
    if p == 0:
        return -math.log1p(-q)
    if p == 1:
        return -math.log(q)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def hybrid_value_and_slope(hit_sum, delta):
    if hit_sum >= 1 - 2 * delta:
        return 0.0, 0.0
    q = 1 - delta - max(0.0, hit_sum)
    return kl(q, delta), -math.log(q * (1 - delta) / (delta * (1 - q)))


def hybrid_lower_bound(config, control):
    """Valid convex outer relaxation; tangent planes underestimate convex f.

    Bounds use unrestricted expected fresh counts, weakening the pre-hit lemma.
    The hard caps and any explicit audit prerequisites are necessary moments of
    actual finite policies. Missing policy-flow constraints are not asserted.
    """
    assert 0 < config["delta"] < 0.5
    worlds, actions = config["worlds"], config["actions"]
    delta, eps = config["delta"], config["epsilon"]
    probs = [outcome_probabilities(config, a) for a in actions]
    cached = set(map(int, config["cached_gold"]))
    bounds = []
    for a in actions:
        permitted = control == "mixed" or (control == "gold_only" and a["kind"] == "gold") or (control == "weak_only" and a["kind"] == "weak")
        if a["kind"] == "gold" and a["case"] in cached:
            permitted = False
        bounds.append((0, a["cap"] if permitted else 0))
    c = np.array([a["cost"] for a in actions], float)
    baseline_a, baseline_b = [c.copy()], [config["budget"]]
    for j, a in enumerate(actions):
        for required in a["requires_gold"]:
            if required in cached:
                continue
            row = np.zeros(len(actions)); row[j] = 1
            matching = [k for k, g in enumerate(actions) if g["kind"] == "gold" and g["case"] == required]
            assert len(matching) == 1
            row[matching[0]] = -a["cap"]
            baseline_a.append(row); baseline_b.append(0.0)
    all_worlds = []
    for ti, theta in enumerate(worlds):
        pairs = []
        rows, rhs = list(baseline_a), list(baseline_b)
        for oi, other in enumerate(worlds):
            if abs(theta["target"] - other["target"]) <= 2 * eps + 64 * np.finfo(float).eps:
                continue
            hit = np.array([a["kind"] == "gold" and theta["labels"][a["case"]] != other["labels"][a["case"]] for a in actions], float)
            information = np.zeros(len(actions))
            for j, a in enumerate(actions):
                if a["kind"] == "weak":
                    p, q = probs[j][ti], probs[j][oi]
                    assert np.all(p > 0) and np.all(q > 0), "Prototype assumes full-support weak kernels."
                    information[j] = np.sum(p * np.log(p / q))
            if not np.any(information > 0):
                rows.append(-hit); rhs.append(-(1 - 2 * delta))
            else:
                pairs.append({"alternative": oi, "hit": hit, "information": information})
                for s in np.linspace(0, 1 - 2 * delta, 5):
                    f, slope = hybrid_value_and_slope(s, delta)
                    rows.append(slope * hit - information)
                    rhs.append(-f + slope * s)
        iteration = 0
        residual = None
        while True:
            result = linprog(c, A_ub=csr_matrix(np.asarray(rows)), b_ub=np.asarray(rhs),
                             bounds=bounds, method="highs")
            if not result.success:
                assert result.status == 2, result.message
                all_worlds.append({"world": theta["id"], "infeasible": True,
                                   "status": result.message})
                break
            violations = []
            for pair in pairs:
                s = float(pair["hit"] @ result.x)
                f, slope = hybrid_value_and_slope(s, delta)
                violation = f - pair["information"] @ result.x
                if violation > 1e-9:
                    violations.append((violation, pair, s, f, slope))
            residual = max((r[0] for r in violations), default=0.0)
            if not violations or iteration >= 80:
                all_worlds.append({"world": theta["id"], "infeasible": False,
                                   "lower_bound": float(result.fun), "expected_count_relaxation": result.x.tolist(),
                                   "cut_iterations": iteration, "nonlinear_violation": float(residual),
                                   "linear_constraints": len(rows)})
                break
            for _, pair, s, f, slope in violations:
                rows.append(slope * pair["hit"] - pair["information"])
                rhs.append(-f + slope * s)
            iteration += 1
    any_infeasible = any(x["infeasible"] for x in all_worlds)
    return {"control": control, "worlds": all_worlds, "infeasible": any_infeasible,
            "prior_average_lower_bound": None if any_infeasible else float(np.dot(config["prior"], [r["lower_bound"] for r in all_worlds])),
            "scope": "Numerical lower bound from valid tangent underestimators plus exact semantic-twin hitting constraints; separate per-world relaxations need not correspond to one common policy."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frozen_path = OUT / "SYNTHETIC_CONFIGURATION_FREEZE_20261208.json"
    roster = configuration_roster()
    freeze = {"status": "synthetic research protocol; no benchmark inputs", "source_sha256": sha(pathlib.Path(__file__)),
              "scope": "Exact finite toy policies and necessary lower bounds; not a model fit, fresh evaluation, or novelty score.",
              "controls": ["mixed", "gold_only", "weak_only"], "configurations": roster,
              "roster_sha256": hashlib.sha256(canonical(roster).encode()).hexdigest(),
              "planned_checks": ["one gold exact cost 10(1−2delta)",
                                 "one known binary weak test: lower convex envelope of (error,cost)=(.5,0),(.2,1),(0,10)",
                                 "common-policy flow, per-world errors, terminal mass and primal/dual LP equality",
                                 "hybrid relaxation does not exceed exact policy expected cost"]}
    if args.freeze:
        if frozen_path.exists():
            assert json.loads(frozen_path.read_text()) == freeze, "Existing freeze differs; preserve rather than overwrite."
        else:
            frozen_path.write_text(json.dumps(freeze, indent=2) + "\n")
        print(json.dumps({"freeze": str(frozen_path), "sha256": sha(frozen_path)}), flush=True)
    if not args.run:
        return
    assert frozen_path.exists(), "Freeze synthetic roster before execution."
    assert json.loads(frozen_path.read_text()) == freeze
    summary = []
    for config in roster:
        for control in freeze["controls"]:
            out = OUT / f"{config['name']}__{control}.json"
            if out.exists():
                record = json.loads(out.read_text())
                assert record["freeze_sha256"] == sha(frozen_path)
                assert record["configuration"] == config
            else:
                exact = solve_exact(config, control)
                lower = hybrid_lower_bound(config, control)
                if exact["success"]:
                    assert not lower["infeasible"]
                    assert lower["prior_average_lower_bound"] <= exact["expected_incremental_cost"] + 1e-7
                    for k, world in enumerate(lower["worlds"]):
                        assert world["lower_bound"] <= exact["world_costs"][k] + 1e-7
                record = {"freeze_sha256": sha(frozen_path), "configuration": config,
                          "exact": exact, "hybrid_lower_bound": lower}
                out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
            exact, lower = record["exact"], record["hybrid_lower_bound"]
            row = {"configuration": config["name"], "control": control,
                   "exact_feasible": exact["success"], "cost": exact.get("expected_incremental_cost"),
                   "hybrid_lower_bound": lower["prior_average_lower_bound"],
                   "nodes": exact["nodes"], "variables": exact["variables"],
                   "record": str(out.relative_to(ROOT)), "sha256": sha(out)}
            summary.append(row)
            print(json.dumps(row), flush=True)
    look = {(r["configuration"], r["control"]): r for r in summary}
    assert abs(look[("one_binary_gold", "mixed")]["cost"] - 8.0) < 1e-7
    assert abs(look[("one_binary_known_weak", "mixed")]["cost"] - 5.5) < 1e-7
    report = {"status": "complete", "freeze_sha256": sha(frozen_path), "source_sha256": sha(pathlib.Path(__file__)),
              "results": summary, "analytic_checks_passed": True,
              "scope": "All predeclared synthetic configurations and controls retained. No actual benchmark input or outcome used. Exact means finite action/decision model, within reported solver tolerances; no general approximation or novelty result is asserted."}
    summary_path = OUT / "SYNTHETIC_QUERY_COMPLEXITY_SUMMARY_20261208.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"complete": str(summary_path), "sha256": sha(summary_path)}), flush=True)


if __name__ == "__main__":
    main()
