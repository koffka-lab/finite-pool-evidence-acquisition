"""Matched committed-source calibration for the expenditure development check.

The shared arm calls the immutable residual controller directly. The independent
arm has exactly one eligible weak production source and audits only that source.
It receives delta_Q / n_clients, with no risk split across unused sources.
Neither arm receives true labels or channel hypotheses outside paid receipts.
"""
from __future__ import annotations
import json
import time
import numpy as np
from stochastic_calibration import FiniteCalibration
from stochastic_moments import make_correction_bank, freeze_moment_plan, acquire_moment
from family_quotient_controller import choose_audit
from task_quotient_information import build_task_quotient
from pilot_residual_controller import acquire_residual_policy, fit_pilot_head, ResidualWorkspace


class SingleSourceCalibration(FiniteCalibration):
    """One predeclared source's LR process, using the full client risk allowance."""

    def __init__(self, menu, source, *, delta_Q=.01, epoch=0):
        if int(source) != source or source not in range(menu.n_sources):
            raise ValueError("A valid committed source is required")
        super().__init__(menu, delta_Q=delta_Q, epoch=epoch)
        self.source = int(source)

    def update(self, receipt):
        if receipt.source != self.source:
            raise ValueError("Independent calibration cannot use another source's receipt")
        return super().update(receipt)

    def record(self):
        answer = super().record()
        answer.update(kind="single_production_source_e_process", committed_source=self.source,
                      permitted_audit_sources=[self.source],
                      unused_source_risk_split=False,
                      source_transfer=False)
        return answer


def acquire_committed_policy(store, C, p, *, transfer=True, fraction=.1, seed=0,
                             pilot_n=16, pilot_rounds=150, audit_fraction=.2,
                             audit_cap=64, fixed_source=1, delta_Q=.01,
                             delta_M=.05, Rmax=4.):
    """Same pilot, residual geometry, budget, estimator, and final target in both arms."""
    if transfer:
        return acquire_residual_policy(
            store, C, p, policy="fixed_shared", fraction=fraction, seed=seed,
            pilot_n=pilot_n, pilot_rounds=pilot_rounds, audit_fraction=audit_fraction,
            audit_cap=audit_cap, fixed_source=fixed_source,
            delta_Q=delta_Q, delta_M=delta_M, Rmax=Rmax)

    c0, w0 = time.process_time(), time.perf_counter()
    menu, X = store.menu, store.X_by_client
    if store.epoch != 0 or any(store.known(i) for i in range(menu.n_clients)):
        raise ValueError("This development protocol starts at epoch zero with empty paid banks")
    if fixed_source not in range(menu.n_sources):
        raise ValueError("Unknown committed source")
    budgets = np.array([fraction * len(x) * g for x, g in zip(X, menu.gold_prices)])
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
    sources = (fixed_source,)
    workspace = ResidualWorkspace.build(store, C, p, bank, Wpilot, score_ids, sources)
    cal = SingleSourceCalibration(menu, fixed_source, delta_Q=delta_Q, epoch=store.epoch)
    quotient = build_task_quotient(menu, C, bank, production_sources=sources)
    audits, gates = [], []
    rng = np.random.default_rng(np.random.SeedSequence([seed, 61721]))
    audit_spent = np.zeros(menu.n_clients)
    for i, x in enumerate(X):
        for t in range(audit_cap):
            remaining = len(store.remaining(i))
            current_room = budgets[i] - spent[i]
            current = workspace.options(cal, i, current_room, remaining, len(x))[0]
            room = min(budgets[i] * audit_fraction - audit_spent[i],
                       current_room - menu.gold_prices[i])
            if room <= 0:
                break
            proposal = choose_audit(store, cal, i, room, rng, sources, quotient=quotient)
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
        support = cal.confidence(i) if correction.source >= 0 else tuple(range(menu.n_hypotheses))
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
    calibration = cal.record()
    planner_payload = json.dumps({"allocation": allocation, "pilot": pilot, "gate": gates,
                                 "workspace": workspace.record, "calibration": calibration,
                                 "quotient": quotient.record()}, separators=(",", ":"),
                                allow_nan=False).encode()
    return {
        "moment": moment, "allocation": allocation, "calibration": calibration, "audits": audits,
        "pilot": pilot, "residual_workspace": workspace.record, "optional_audit_gate": gates,
        "task_quotient": quotient.record(), "policy": "fixed_independent", "budget": float(budgets.sum()),
        "resources": store.resources(), "serialized_planner_bytes": len(planner_payload),
        "extra_logical_communication_bytes": pilot["logical_training_bytes"]
            + pilot["logical_curvature_setup_bytes"] + len(planner_payload),
        "controller_and_acquisition_cpu_seconds": time.process_time() - c0,
        "controller_and_acquisition_wall_seconds": time.perf_counter() - w0,
        "scope": "Committed-source split-pilot residual planning with source-specific calibration",
        "global_robust_MSE_optimization_claim": False,
        "pilot_variance_is_confidence_certificate": False,
        "old_exact_H_uniform_gradient_certificate_applies": False,
        "audit_gate_scope": "Frozen pilot-statistics model only; accounts for new-anchor alpha and price, not future covariance learning or test loss",
        "no_transfer_risk_scope": "The sole predeclared production source receives delta_Q/n_clients; no unused-source split",
    }
