"""Independent development-only numerical checks for the joint-grid wrapper."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import time
import numpy as np
import run_joint_ppssl as run
from federated_learning import probabilities
from historical_pilot_recycling_20261208 import build_blended_ppssl, blended_ppssl_components, build_historical_recycled
from pilot_recycling_stable_replay import build_online_reference, online_components
from paired_gradient_replay import build_paired_bank


def soft_loss(W, X, T):
    if len(X) == 0:
        return 0.
    Z = X @ W.T
    mx = Z.max(axis=1)
    H = mx + np.log(np.exp(Z - mx[:, None]).sum(axis=1))
    return float(np.mean(H - np.sum(T * Z, axis=1)))


def independent_objective(W, op, lam):
    value = 0.
    for b in op.clients:
        A, R, S = b["A"], b["R"], b["S"]
        na, nr, ns = A.stop - A.start, R.stop - R.start, S.stop - S.start
        gamma, p = b["gamma"], b["p"]
        base = p * na / b["N"] * soft_loss(W, op.X[A], b["T_A"])
        if nr:
            base += p * b["alpha"] * soft_loss(W, op.X[R], b["T_R"])
            if ns:
                base += lam * p * b["alpha"] * (soft_loss(W, op.X[S], b["F_S"])
                                                            - soft_loss(W, op.X[R], b["F_R"]))
        value += (1 - gamma) * base + gamma * p * soft_loss(W, op.X[A], b["T_A"])
    return value


def main():
    cfg = run.load_config("development")
    checks = []
    total_cpu_start, total_wall_start = time.process_time(), time.perf_counter()
    for task, source, pilot, ratio in [("coarse", 0, 4, 2.), ("fine", 3, 16, 4.)]:
        recipe = next(r for r in cfg["recipes"] if r["feature_sigma"] == .3 and
            r["ontology"] == task and r["budget_fraction"] == .05 and
            (r["method"]["source"], r["method"]["pilot_n"], r["method"]["unlabeled_ratio"]) == (source, pilot, ratio))
        ctx = run.context(7101, .3, cfg)
        paid, C = run.core.acquire(ctx, recipe, cfg)
        ledger_cost = sum(e.get("price", 0.) for e in paid["ledger"])
        assert abs(ledger_cost - paid["resources"]["total_cost"]) < 1e-7
        assert ledger_cost <= recipe["budget_fraction"] * ctx["whole_gold"] + 1e-7
        for i in range(8):
            actual = sum(e.get("price", 0.) for e in paid["ledger"] if e.get("client") == i)
            assert actual <= recipe["budget_fraction"] * len(ctx["X"][i]) * ctx["menu"].gold_prices[i] + 1e-7
        bank_hash = __import__("hashlib").sha256(run.encode(paid)).hexdigest()
        original = build_online_reference(ctx["public"], paid, C)
        zero = build_blended_ppssl(ctx["public"], paid, C, multiplier=0., cap=recipe["budget_fraction"])
        rng = np.random.default_rng(623)
        W = rng.normal(scale=.03, size=zero.shape)
        old_g, old_d = online_components(W, original)
        new_g, new_d = blended_ppssl_components(W, zero)
        zero_error = max(float(np.max(np.abs(old_g - new_g))), float(np.max(np.abs(old_d - new_d))))
        assert zero_error < 1e-12
        assert abs(zero.sample_L - original.sample_L) < 1e-12
        max_derivative_error = 0.
        max_power_error = 0.
        for multiplier in run.MULTIPLIERS:
            op = build_blended_ppssl(ctx["public"], paid, C, multiplier=multiplier, cap=recipe["budget_fraction"])
            for b in op.clients:
                m = b["A"].stop - b["A"].start
                nominal = int(np.floor(b["N"] * recipe["budget_fraction"] + 1e-12))
                expected = min(1., max(0., multiplier * m * (b["N"] - nominal) / ((b["N"] - m) * nominal)))
                assert abs(expected - b["gamma"]) < 1e-14
            lam = .43
            g, d = blended_ppssl_components(W, op)
            grad = g + lam * d
            direction = rng.normal(size=W.shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-5
            finite = (independent_objective(W + eps * direction, op, lam)
                      - independent_objective(W - eps * direction, op, lam)) / (2 * eps)
            analytic = float(np.sum(grad * direction))
            error = abs(finite - analytic)
            max_derivative_error = max(max_derivative_error, error)
            assert error < 1e-8
            finite_power = ((np.linalg.norm(g + (lam + eps) * d) ** 2)
                          - (np.linalg.norm(g + (lam - eps) * d) ** 2)) / (2 * eps)
            analytic_power = 2 * float(np.sum(grad * d))
            max_power_error = max(max_power_error, abs(finite_power - analytic_power))
            assert abs(finite_power - analytic_power) < 1e-9
            G0, G1 = np.asarray(op.record["lambda0_gram"]), np.asarray(op.record["lambda1_gram"])
            for weight in [0., .25, .5, .75, 1.]:
                L = .5 * np.linalg.eigvalsh((1 - weight) * G0 + weight * G1)[-1]
                assert L <= op.sample_L + 1e-13
        assert __import__("hashlib").sha256(run.encode(paid)).hexdigest() == bank_hash
        start = time.process_time()
        rows, measured = run.run_bank(ctx, recipe, cfg, run.SCRATCH / "preflight")
        bench = time.process_time() - start
        assert len(rows) == 55
        checks.append({"task": task, "source": source, "pilot": pilot, "ratio": ratio,
            "zero_gradient_max_error": zero_error, "objective_derivative_max_error": max_derivative_error,
            "power_derivative_max_error": max_power_error,
            "whole_five_mixture_bank_cpu_seconds": bench, "continuation_cpu_seconds": measured,
            "budget_and_ledger_match": True, "bank_unchanged_by_all_mixtures": True})
    old = __import__("json").loads((run.INPUT_ROOT / "original_confirmation_configuration.json").read_text())
    recipe = next(r for r in old["recipes"] if r["candidate"] and r["ontology"] == "fine"
                  and r["feature_sigma"] == .3 and r["reference_budget_fraction"] == .05)
    ctx = run.context(7101, .3, cfg)
    paid, C = run.core.acquire(ctx, recipe, cfg)
    base = build_paired_bank(ctx["public"], paid)
    zero = build_historical_recycled(ctx["public"], paid, multiplier=0., candidate_cap=recipe["budget_fraction"])
    assert np.max(np.abs(base.moment - zero.moment)) < 1e-11
    assert abs(base.sample_L - zero.sample_L) < 1e-12
    result = {"pass": True, "development_only": True, "seeds": [7101], "configuration_sha256": cfg["_sha"],
              "source_sha256": run.source_hashes(), "independent_objective_and_power_checks": checks,
              "candidate_zero_mixture_recovers_base_moment_and_gram": True,
              "cpu_seconds": time.process_time() - total_cpu_start,
              "elapsed_seconds": time.perf_counter() - total_wall_start}
    run.write_json(run.ROOT / "preflight.json", result)
    print(__import__("json").dumps(result, indent=2))


if __name__ == "__main__":
    main()
