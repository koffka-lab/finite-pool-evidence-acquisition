"""Run with python -m unittest discover -s comparison/labeling."""
import json
import unittest
import numpy as np
from methods import calm_ts, salient, _gate, _smote


def example(n, const=False):
    rng = np.random.default_rng(181)
    x = rng.normal(size=(n, 7))
    y = (x[:, 0] + x[:, 2] + .2 * rng.standard_normal(n) > .05).astype(int)
    if const:
        x.fill(1.)
        y.fill(1)
    weak = np.clip(.8 * y[:, None] + .1 + rng.normal(scale=.45, size=(n, 3)), 0., 1.)
    return x, np.column_stack([y, weak]), rng.permutation(n)[:max(1, n // 10)]


class TestProtocols(unittest.TestCase):
    def run_checked(self, method, x, evidence, pilot, frac, seed=184):
        prices = np.array([40., 1., 2., 4.])
        cap = int(len(x) * 40 * frac)
        seen = np.zeros_like(evidence, dtype=bool)

        def buy(rows, sources):
            assert rows.ndim == sources.ndim == 1
            idx = np.ix_(rows, sources)
            self.assertFalse(seen[idx].any())
            seen[idx] = True
            self.assertLessEqual(seen.sum(axis=0) @ prices, cap)
            return evidence[idx]
        pred, info = method(x, buy, prices, cap, pilot, seed)
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["spent"], seen.sum(axis=0) @ prices)
        self.assertEqual(info["source_counts"], seen.sum(axis=0).tolist())
        self.assertTrue(seen[pilot, 0].all())
        self.assertEqual(set(info["gold_indices"]), set(np.flatnonzero(seen[:, 0])))
        self.assertTrue(np.isin(pred, [0, 1]).all())
        self.assertEqual(pred.shape, (len(x),))
        self.assertTrue(np.array_equal(pred[seen[:, 0]], evidence[seen[:, 0], 0]))
        self.assertEqual(sorted(info["gold_indices"] + info["accepted_indices"] +
                                info["abstained_indices"]), list(range(len(x))))
        return pred, info, seen

    def test_budget_and_unobserved_label_invariance(self):
        x, evidence, pilot = example(146)
        for method in (calm_ts, salient):
            for frac in (.25, .40, .60):
                pred, info, seen = self.run_checked(method, x, evidence, pilot, frac)
                altered = np.where(seen, evidence, 1 - evidence)
                alt, log, _ = self.run_checked(method, x, altered, pilot, frac)
                self.assertTrue(np.array_equal(pred, alt))
                self.assertEqual(info, log)

    def test_tiny_and_constant(self):
        for n in (5, 13, 23):
            x, evidence, pilot = example(n, const=True)
            for method in (calm_ts, salient):
                self.run_checked(method, x, evidence, pilot, .6)

    def test_gate_quantile_and_low_support(self):
        p = np.array([.99, .98, .997] * 15 + [.90, .09, .11] * 15).reshape(-1, 3)
        p = np.stack((1 - p, p), axis=2)
        ids = np.r_[0:10, 15:25]
        yhat, accepted, queue, info = _gate(p, ids, np.ones(len(ids)), 22)
        self.assertEqual(info["calibration_errors"], 10)
        self.assertLess(info["threshold"], 1.)
        self.assertTrue(accepted[10:15].all())
        self.assertFalse(accepted[ids].any())
        self.assertTrue(np.all(np.diff(np.array(info["scores"])[queue]) >= 0))
        _, acc, _, _ = _gate(p, ids[:-1], np.ones(len(ids) - 1), 22)
        self.assertFalse(acc.any())

    def test_smote_interpolation(self):
        x = np.array([[0.], [1.], [2.], [4.], [8.]])
        z, y = _smote(x, np.array([0, 0, 0, 1, 1]), np.random.default_rng(17))
        self.assertEqual(np.bincount(y).tolist(), [3, 3])
        self.assertTrue(4 <= z[-1, 0] <= 8)


if __name__ == "__main__":
    unittest.main()
