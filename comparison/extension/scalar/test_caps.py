"""Offline guards for hard caps, truncation, repeats and exact receipt reconstruction."""
import unittest
from acquire import affordable_counts, np, HERE, core, make_planner, protocol
from report import check_actions, outcome
from pack import transform, unpack, encoded


class HardGate(unittest.TestCase):
    def test_quote(self):
        def fit(room):
            return affordable_counts([4,10],np.array([10,4]),np.array(room))
        self.assertEqual(fit([100,12]), [4,3])
        self.assertEqual(fit([40,11.99]), [4,2])
        with self.assertRaises(ValueError):
            fit([9,20])

    def test_same_total_fails_local(self):
        prices = np.tile([40,1,4,12,24],(8,1))
        counts = np.zeros_like(prices)
        counts[0,0] = 200
        w = dict(seed=0,census=40*1024*8,truth=.1)
        bills = (counts*prices).sum(1)
        with self.assertRaises(ValueError):
            outcome(w,.1,'capped',.1,counts,bills,prices)
        self.assertEqual(outcome(w,.1,'pooled',.1,counts,bills,prices)['returned'],1)

    def test_paid_refresh(self):
        prices = np.tile([40,1,4,12,24],(8,1))
        receipt = [0,0,[100],[3],[0],1.]
        with self.assertRaises(ValueError):
            check_actions([receipt,receipt],prices)

    def test_archive_roundtrip(self):
        w = next(unpack(HERE/'receipts.jsonl.xz'))
        before = encoded(w)
        self.assertEqual(before,encoded(transform(transform(w,False),True)))

    def test_unmodified_planner(self):
        cfg = protocol()
        seed = cfg['confirmation_seeds'][0]
        X,p,m,y,h,_ = core.make_world(seed,cfg)
        cache = core.CorrectionCache(m,m.coarse)
        cfg['cumulative_cap_fractions'][0] = .10
        def plan(fn):
            store = core.PaidEvidenceStore(m,X,y,h[0],seed=seed)
            return fn(store,p,m.coarse,cache,'shared',.10,cfg,seed+1000)
        self.assertEqual(plan(core.plan_channel_policy),plan(make_planner()))


if __name__ == '__main__':
    unittest.main()
