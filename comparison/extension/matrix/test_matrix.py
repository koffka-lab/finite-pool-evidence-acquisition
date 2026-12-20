"""Checks for score fidelity, paid replay and the common terminal planner."""
import csv
import gzip
import json
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matrix import core, edge_gain, planner, Scores, np
import tight
import fast
from run import PROTOCOL, csv_bytes, summarize
from analyse_matrix import intervals


class ScoresTest(unittest.TestCase):
    def setUp(self):
        self.menu = core.build_unknown_family_menu(n_clients=1)

    def test_effecxtive_identity(self):
        # Explicit Algorithm 1 sum over categorical responses.
        p = np.arange(1, 13, dtype=float) / 78
        for C in (self.menu.coarse, np.eye(12)):
            table = Scores(self.menu, C)
            for a in range(4):
                for y in range(12):
                    q = np.stack([h[a][:,y] for h in self.menu.kernels[0]])
                    pi = np.bincount(table.groups,p)
                    mass = p @ q
                    expected = -(pi @ pi)
                    for o, prob in enumerate(mass):
                        posterior = np.bincount(table.groups, p*q[:,o]/prob)
                        expected += prob*(posterior @ posterior)
                    self.assertAlmostEqual(expected, edge_gain(p,q,table.groups), places=13)
                    self.assertAlmostEqual(expected, table.table(p,0,True)[a,y], places=13)
                    self.assertEqual(core.task_information(p,q,table.groups),
                                     table.table(p,0,False)[a,y])

    def test_irrelevant_observation(self):
        self.assertAlmostEqual(edge_gain(np.array([.2,.8]), np.array([[.1,.9],[.1,.9]]),
                                          np.array([0,1])), 0.)
        # Two hypotheses in the same task class give no edge gain.
        self.assertAlmostEqual(edge_gain(np.array([.2,.8]), np.eye(2), np.array([0,0])), 0.)


class MatrixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(PROTOCOL.read_text())
        cls.seed = cls.cfg['confirmation_seeds'][0]
        cls.X, cls.p, cls.menu, cls.y, cls.truth, _ = core.make_world(cls.seed,cls.cfg)

    def provider(self, responses=None):
        args = self.menu, self.X, self.y, self.truth[0]
        if responses is None:
            return core.PaidEvidenceStore(*args, seed=self.seed)
        return fast.Store(*args, seed=self.seed, responses=responses)

    def test_identical_paid_repeats_and_confidence(self):
        responses = {}
        original = self.provider()
        replay = self.provider(responses)
        # Warm the backend with an unrelated prefix and different call IDs.
        other = self.provider(responses)
        other.audit(2,22,0)
        path = [(i%2, (i//2)%3, i%4) for i in range(100)]
        for key in path:
            other.audit(*key)
        a = core.FiniteCalibration(self.menu,delta_Q=.01,max_epochs=2,epoch=0)
        b = fast.Calibration(self.menu,delta_Q=.01,max_epochs=2,epoch=0)
        for key in path:
            r, s = original.audit(*key), replay.audit(*key)
            self.assertEqual(r,s)
            self.assertEqual(a.update(r),b.update(s))
            np.testing.assert_array_equal(a.posterior(key[0]),b.posterior(key[0]))
            np.testing.assert_array_equal(a.max_log_e,b.max_log_e)
        with self.assertRaises(ValueError):
            b.update(s)
        for key in ('gold_cost','tool_cost','new_gold_labels','fresh_tool_calls','serialized_bytes'):
            self.assertEqual(original.resources()[key],replay.resources()[key])

    def test_information_proposals_match_upstream(self):
        for C in (self.menu.coarse, np.eye(12)):
            store = self.provider()
            cal = core.FiniteCalibration(self.menu, delta_Q=.01, max_epochs=2)
            rng1, rng2 = np.random.default_rng(7), np.random.default_rng(7)
            s = Scores(self.menu,C)
            for _ in range(5):
                action = core.choose_audit(store,cal,0,1000.,rng1,C)
                self.assertEqual(action, s.propose(store,cal,0,1000.,rng2,False))
                cal.update(store.audit(0,*action[:2]))

    def test_first_and_gold_match_at_initial_feasibility(self):
        C = self.menu.coarse
        cache = core.CorrectionCache(self.menu,C)
        p = planner('first', tight.best_local_plan, gold_option=True)
        args = self.p,C,cache,.10,self.cfg,self.seed+1000
        a = tight.execute(self.provider(),*args,p)
        b = tight.execute(self.provider(),*args)
        self.assertTrue(a['success'] and b['success'])
        self.assertEqual(len(a['audits']),0)
        self.assertEqual(len(a['diagnostics']['cost_and_radius_path']),1)
        self.assertEqual(a['moment'],b['moment'])
        self.assertEqual(a['total_cost'],b['total_cost'])

    def test_replay_returned_miss_with_original_provider(self):
        # Isolate the sole returned miss. Use the archived provider and
        # confidence updater without the fast path and match every field.
        seed, eps, cap = 731220035, .05, .25
        cfg = json.loads(PROTOCOL.read_text())
        X, p, menu, y, h, meta = core.make_world(seed,cfg)
        C = np.eye(menu.K)
        cache = core.CorrectionCache(menu,C)
        store = core.PaidEvidenceStore(menu,X,y,h[0],seed=seed)
        plan = planner('effecxtive',tight.best_local_plan,gold_option=True)
        r = tight.execute(store,p,C,cache,eps,cfg,seed+100500,plan)
        target = sum(p[i]/len(x)*C[:,y[i]] @ x for i,x in enumerate(X))
        replay = summarize(store,r,target,'effecxtive',seed,'fine',eps,cap,cfg,h[0],
                           meta['gold_census_tariff'])
        self.assertEqual(replay['miss'],1)
        self.assertEqual(replay['true_exclusions'],1)
        with gzip.open(Path(__file__).parent/'results/requests.csv.gz','rt') as fp:
            misses = [row for row in csv.DictReader(fp) if row['miss']=='1']
        self.assertEqual(csv_bytes([replay]),csv_bytes(misses))

    def test_joint_and_sparse_paired_intervals(self):
        w = np.array([[2.,0.],[1.,1.],[0.,2.]])
        masks = [np.array([True,True]), np.array([True,False]), np.zeros(2,bool)]
        x, y, z = intervals([np.array([1.,3.])]*3, masks, w)
        self.assertLess(x[1],x[0])
        self.assertGreater(x[2],x[0])
        self.assertEqual(y,[1.,None,None])
        self.assertEqual(z,[None,None,None])


if __name__ == '__main__':
    unittest.main()
