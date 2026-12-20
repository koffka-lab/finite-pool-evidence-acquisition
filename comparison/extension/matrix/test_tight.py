"""Exact finite-space checks and paid-provider integration for tight.py."""
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tight
from tight import core
from stochastic_evidence import build_shared_permutation_menu

CFG = dict(moment_delta_per_epoch=.02, channel_delta=.01, whole_run_delta=.05,
           cumulative_cap_fractions=[1.], audit_cap_per_client_epoch=3, audit_share=.20)
C = np.eye(2)
P = np.ones(1)
X = np.array([[.8, .6], [-.6, .8], [-.8, -.6], [.6, -.8]])
Y = np.array([0, 1, 1, 0])


def provider(x=X, y=Y, menu=None):
    if menu is None:
        menu = build_shared_permutation_menu(1, K=2, groups=2,
                                             uniform_noise=(.18, .28, .1, .05))
    return core.PaidEvidenceStore(menu, (x,), (y,), [0], seed=783)


def prepay(ids, weak):
    """A predictable paid subtotal followed by an ordinary single-source plan."""
    def plan(store, p, C, cache, policy, epsilon, cfg, seed):
        store.gold(0, ids)
        cal = core.FiniteCalibration(store.menu, delta_Q=.01, max_epochs=2)
        delta = cfg['moment_delta_per_epoch']
        local = tight.best_local_plan(store, p, C, cache, cal, 0,
                    delta*(epsilon-1e-9)**2, (0,) if weak else ())
        return [local], delta, [], [[[0]]*store.menu.n_sources], {}
    return plan


class ConcentrationTests(unittest.TestCase):
    def test_finite_factors_include_census_and_singleton(self):
        for m in [0, 1, 2, 7, 97]:
            ns, finite, swap = tight.factors(m)
            self.assertEqual(len(ns), m)
            for n in range(1, m+1):
                v = 0. if n == m else (m-n)/(n*(m-1))
                s = 0. if n == m else sum(
                    ((m-n)/(n*(m-j)))**2 for j in range(1, n+1))
                self.assertAlmostEqual(finite[n-1], v, places=14)
                self.assertAlmostEqual(swap[n-1], s, places=14)

    def test_enumerate_weak_variance_and_all_doob_ranges(self):
        # Enumerate the FULL fresh potential table and the ordered SRS.
        # Check every conditional range, including the last outcome in a
        # noisy census, independently of the code for the concentration sum.
        store = provider()
        cache = core.CorrectionCache(store.menu, C)
        m = len(X)
        spec, V, T, _ = tight.design(store, P, C, cache, 0, m, .02, 0, 0, (0,))
        D = spec['D']
        Q = store.menu.kernels[0][0][0]
        truth = (C[:, Y]-.5) @ X/m
        self.assertGreater(V[-1], 0.)
        self.assertGreater(T[-1], 0.)
        for n in range(1, m+1):
            paths = []
            for responses in itertools.product(range(2), repeat=m):
                mass = math.prod(Q[r, y] for r, y in zip(responses, Y))
                for indices in itertools.permutations(range(m), n):
                    sampled = [responses[j] for j in indices]
                    estimate = D[:, sampled] @ X[list(indices)]/n
                    error = np.linalg.norm(estimate-truth)
                    paths.append((responses+indices, mass/math.perm(m, n), error, estimate))
            self.assertAlmostEqual(sum(t[1] for t in paths), 1.)
            mean = sum(p*z for _, p, _, z in paths)
            np.testing.assert_allclose(mean, truth, atol=2e-14)
            self.assertLessEqual(sum(p*f*f for _, p, f, _ in paths), V[n-1]+1e-14)
            ranges = [math.sqrt(spec['noise_diameter_squared'])/m]*m
            ranges += [0. if n == m else math.sqrt(spec['diameter_squared'])*(m-n)/(n*(m-j))
                       for j in range(1, n+1)]
            self.assertAlmostEqual(T[n-1], .5*math.log(50)*sum(d*d for d in ranges))
            for level, bound in enumerate(ranges):
                groups = {}
                for seq, p, f, _ in paths:
                    children = groups.setdefault(seq[:level], {})
                    pair = children.setdefault(seq[level], [0., 0.])
                    pair[0] += p*f
                    pair[1] += p
                for children in groups.values():
                    values = [a/b for a, b in children.values()]
                    self.assertLessEqual(max(values)-min(values), bound+5e-14)

    def test_gold_diameter_and_census(self):
        store = provider()
        spec, V, T, _ = tight.design(store, P, C, None, 0, 4, .02)
        self.assertEqual((V[-1], T[-1]), (0., 0.))
        for y, z in itertools.product(range(2), repeat=2):
            for x, t in itertools.product(X, repeat=2):
                dist2 = np.linalg.norm(np.outer(C[:, y]-.5, x) - np.outer(C[:, z]-.5, t))**2
                self.assertLessEqual(dist2, spec['diameter_squared'])
        self.assertAlmostEqual(V[1], .5 * (4-2)/(2*(4-1)), places=11)

    def test_unsplit_gold_integer_allocation(self):
        store = provider()
        for eps in [.02, .9, 1.6, 5.]:
            result = tight.gold_plan(store, P, C, eps, .02)
            _, V, T, _ = tight.design(store, P, C, None, 0, 4, .02)
            count = next(k+1 for k in range(4) if math.sqrt(V[k])+math.sqrt(T[k]) <= eps)
            self.assertEqual(result[0]['n'], count)
            self.assertLessEqual(tight.radius(result, .02, 'gold'), eps)


class PaidTests(unittest.TestCase):
    def test_exact_subtotal_including_empty_residual(self):
        for known in [[1], [0, 2, 3], [0, 1, 2, 3]]:
            store = provider()
            cache = core.CorrectionCache(store.menu, C)
            r = tight.execute(store, P, C, cache, .001, CFG, 55, prepay(known, False))
            self.assertTrue(r['success'])
            self.assertEqual(r['radius'], 0.)
            self.assertEqual(r['gold_count_total'], len(X))
            self.assertEqual(r['local_plans'][0]['n'], len(X)-len(known))
            np.testing.assert_allclose(r['moment'], C[:, Y] @ X/len(X), atol=1e-14)

    def test_centered_weak_committed_after_gold(self):
        # Nonzero residual feature sum makes a missing centering offset visible.
        x, y = np.tile(X, (32, 1)), np.tile(Y, 32)
        store = provider(x, y)
        cache = core.CorrectionCache(store.menu, C)
        r = tight.execute(store, P, C, cache, .35, CFG, 55, prepay([0], True))
        self.assertTrue(r['success'])
        self.assertEqual(r['certificate'], 'centered')
        self.assertFalse(r['gold_only_estimate'])
        local = r['local_plans'][0]
        self.assertEqual(local['source'], 0)
        (batch,) = [e for e in r['ledger'] if e['operation'] == 'tool']
        self.assertNotIn(0, batch['ids'])
        expected = C[:, y[:1]] @ x[:1]/len(x) + .5*x[1:].sum(0)/len(x)
        expected += (len(x)-1)/len(x) * (np.array(local['D'])[:, batch['outcomes']]
                    @ x[batch['ids']])/local['n']
        np.testing.assert_allclose(r['moment'], expected, atol=1e-14)
        self.assertAlmostEqual(r['production_planned_cost'],
                               min(d['cost'] for d in r['diagnostics']['candidates']))
        self.assertLessEqual(math.sqrt(r['variance']) + math.sqrt(r['tail_squared'])
                             + r['bias'], r['radius']+1e-14)
        self.assertLessEqual(r['radius'], .35)

    def test_abstention_retains_charges_without_production(self):
        store = provider()
        cache = core.CorrectionCache(store.menu, C)
        cfg = dict(CFG, cumulative_cap_fractions=[.4])
        r = tight.execute(store, P, C, cache, .01, cfg, 55, prepay([1], False))
        self.assertFalse(r['success'])
        self.assertIsNone(r['moment'])
        self.assertEqual(r['total_cost'], 40.)
        self.assertEqual(r['streams'], [])
        self.assertEqual(len(r['ledger']), 1)

    def test_incompatible_support_is_rejected(self):
        menu = build_shared_permutation_menu(1, K=4, groups=2)
        store = provider(menu=menu)
        cache = core.CorrectionCache(menu, np.eye(4))
        # A decoder for one permutation is invalid under the other.
        self.assertIsNone(tight.design(store, P, np.eye(4), cache, 0, 4, .02, 1, 0, (0, 1)))
        with self.assertRaises(ValueError):
            tight.design(store, P, np.eye(4), cache, 0, 4, .02, 1, 0, ())

    def test_gold_uses_only_its_funded_risk(self):
        with self.assertRaises(ValueError):
            tight.execute(provider(), P, C, None, .1, CFG, 5, delta=.026)
        with self.assertRaises(ValueError):
            tight.execute(provider(), P, C, None, .1, CFG, 5, prepay([0], True), delta=.025)
        r = tight.execute(provider(), P, C, None, .1, CFG, 5, delta=.025)
        self.assertEqual(r['delta_m'], .025)
        self.assertEqual(r['radius'], 0.)


if __name__ == '__main__':
    unittest.main()
