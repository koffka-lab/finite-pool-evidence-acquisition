"""Independent algebra, sample, panel, interval and audit checks."""
import unittest
from itertools import combinations

import numpy as np
import pandas as pd

from compare import EST, HERE, N, NEW, PANEL, estimate
from acquire import START, draw, pools
from audit import audit

RESULTS = HERE/"results"


class SimpleControls(unittest.TestCase):
    def test_fixed_difference_enumeration(self):
        z = np.array([.9,.8,.4,.7,.6])
        y = np.array([0,1,0,0,1])
        points = []
        for k in combinations(range(len(z)), 3):
            ids = np.array(k)
            fixed, regression = estimate(z, ids, y[ids])
            self.assertAlmostEqual(fixed[1], z.mean()+(y[ids]-z[ids]).mean())
            points.append(fixed[1])
            b, a = np.polyfit(z[ids], y[ids], 1)
            self.assertAlmostEqual(regression[1], a+b*z.mean())
        self.assertAlmostEqual(np.mean(points), y.mean())

    def test_degenerate_samples(self):
        rows = estimate([.9,.9,.9,.1], [0,1,2], [1,1,0])
        self.assertEqual(rows[1][2], 0.)
        self.assertEqual(rows[1][1], 2/3)
        self.assertLess(estimate([.9,.8,.1], [0,1], [0,0])[0][1], 0.)
        with self.assertRaises(ValueError):
            estimate([.9,.8,.1], [0,0], [0,1])

    def test_one_real_pair(self):
        data, _ = pools()
        req = pd.read_csv(RESULTS/"requests.csv.gz").iloc[:2]
        self.assertEqual(req.method.tolist(), NEW)
        r = req.iloc[0]
        self.assertEqual(r.seed, START)
        X, D = data[r.task, r["view"], r.bank]
        pilot, seed = draw(START)
        ids = np.r_[pilot, np.random.default_rng(seed).permutation(
            np.setdiff1d(np.arange(N), pilot))[:r.gold-len(pilot)]]
        changed = D.copy()
        seen = np.zeros(D.shape, bool)
        seen[ids,0] = True
        changed[~seen] = 1.-changed[~seen]
        first = estimate(1-X[:,6], ids, D[ids,0])
        self.assertEqual(first, estimate(1-X[:,6], ids, changed[ids,0]))
        checks = pd.read_csv(RESULTS/"audits.csv.gz")
        for row, (_, point, b, _) in zip(req.itertuples(), first, strict=True):
            self.assertAlmostEqual(row.slope, b)
            self.assertAlmostEqual(row.estimate, point)
            for looks in [1,5]:
                comp = audit(point, seen, row.spent, D, START, looks)
                saved = checks[(checks.id == row.id) & (checks.looks == looks)]
                self.assertEqual(len(saved), 3)
                for a in saved.itertuples():
                    for field in ["lo","hi","success","tariff","sample","observed","radius"]:
                        self.assertAlmostEqual(getattr(a, field), comp[a.epsilon][field])

    def test_aggregate_families(self):
        tab = pd.read_csv(RESULTS/"summary.csv").set_index(["cap","method"])
        panel = pd.read_csv(RESULTS/"panels.csv")
        self.assertEqual(len(panel), 12*33)
        avg = panel.groupby(["cap","method"]).loss.mean().reindex(tab.index)
        np.testing.assert_allclose(tab.mae, avg, atol=1e-9)
        self.assertEqual(len(panel.groupby(PANEL)), 12)
        contrasts = pd.read_csv(RESULTS/"mae_contrasts.csv")
        self.assertEqual(len(contrasts), 165)
        self.assertEqual(contrasts.critical.nunique(), 1)
        for r in contrasts.itertuples():
            self.assertAlmostEqual(r.difference, tab.loc[(r.cap,r.method),"mae"]-
                                    tab.loc[(r.cap,r.base),"mae"])
            self.assertAlmostEqual(r.upper-r.lower, 2*r.critical*r.bootstrap_se)
        for field in ["tariff","return_pp"]:
            ci = pd.read_csv(RESULTS/f"schedule_{field}_contrasts.csv")
            self.assertEqual(len(ci), 99)
            self.assertEqual(ci.critical.nunique(), 1)

    def test_audits_and_totals(self):
        req = pd.read_csv(RESULTS/"requests.csv.gz")
        checks = pd.read_csv(RESULTS/"audits.csv.gz").merge(req, on="id", validate="many_to_one")
        self.assertEqual(len(checks), 27648)
        self.assertTrue((checks.tariff == checks.spent + checks["sample"]*40).all())
        self.assertTrue((checks.tariff <= 4380).all())
        radius = np.maximum(checks.estimate-checks.lo/N, checks.hi/N-checks.estimate)
        np.testing.assert_allclose(radius, checks.radius, atol=1e-10)
        self.assertTrue((checks.success == (radius <= checks.epsilon)).all())
        self.assertTrue((checks.misses == (checks.success.astype(bool)
                        & (checks.loss > 100*checks.epsilon))).all())
        for r in pd.read_csv(RESULTS/"schedule_totals.csv").itertuples():
            prev = pd.read_csv(EST/"results"/"schedule_totals.csv")
            old = prev[(prev.looks == r.looks) & (prev.epsilon == r.epsilon)].iloc[0]
            add = checks[(checks.looks == r.looks) & (checks.epsilon == r.epsilon)]
            self.assertEqual(old.requests + len(add), r.requests)
            self.assertEqual(old.returns + add.success.sum(), r.returns)
            self.assertEqual(old.misses + add.misses.sum(), r.misses)
            self.assertAlmostEqual((old.requests*old.spent+add.tariff.sum())/r.requests, r.spent)


if __name__ == "__main__":
    unittest.main()
