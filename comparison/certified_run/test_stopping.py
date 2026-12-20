"""Deterministic unit tests. No new benchmark worlds or training."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from experiment import core, np, first_plan, execute_first, protocol, HERE, encoded, json
from analyse import cost_intervals

class TestStopping(unittest.TestCase):
    def test_lock_and_executor(self):
        self.assertEqual(encoded(protocol()),encoded(json.loads((HERE/'protocol.json').read_bytes())))
        self.assertIs(execute_first.__code__,core.execute_policy.__code__)
        self.assertIs(execute_first.__globals__['plan_channel_policy'],first_plan)
        self.assertIsNot(core.plan_channel_policy,first_plan)

    def toy(self,initial,after=None,allow=True):
        # Two clients, 10 tariff each, one audit costs 1. Only client 0
        # sees its plan change. No policy sees labels in these tests.
        store=SimpleNamespace(menu=SimpleNamespace(n_clients=2,n_sources=1,gold_prices=[40.,40.]),
                              X_by_client=[[1.],[1.]],epoch=0,ledger=[],total_cost=0.)
        costs=list(initial)
        def buy(i,j,a):
            self.assertTrue(allow)
            self.assertEqual((i,j,a),(0,0,0))
            costs[i]=after
            store.total_cost+=1.
            return SimpleNamespace(gold_price=0.,tool_price=1.)
        def plan(store,p,C,cache,cal,i,target,sources):
            return dict(cost=costs[i],bias=0.,variance=.00001)
        store.audit=buy
        cal=SimpleNamespace(update=lambda x:None,confidence=lambda i:[0])
        cfg=protocol()
        offer=(0,0,'refresh',1.,1.) if allow else None
        with patch.object(core,'choose_audit',return_value=offer), \
             patch.object(core,'best_local_plan',side_effect=plan), \
             patch.object(core,'FiniteCalibration',return_value=cal):
            _,_,actions,_,info=first_plan(store,None,None,None,'shared',.10,cfg,0)
        return actions,info

    def test_global_feasible_without_local_fit(self):
        actions,info=self.toy([15.,5.],allow=False)
        self.assertTrue(info['affordable'])
        self.assertEqual(actions,[])
        self.assertEqual(len(info['cost_and_radius_path']),1)

    def test_stops_at_first_global_fit(self):
        actions,info=self.toy([16.,6.],after=13.)
        self.assertTrue(info['affordable'])
        self.assertEqual(len(actions),1)
        self.assertEqual([r[0] for r in info['cost_and_radius_path']],[22.,20.])

    def test_no_audit_no_feasible(self):
        actions,info=self.toy([20.,10.],allow=False)
        self.assertFalse(info['affordable'])
        self.assertEqual(actions,[])

    def test_interval_guards(self):
        draws=np.array([[0,1,2],[2,2,2],[1,1,2]])
        masks=[np.array([True,True,False]),np.ones(3,bool),np.zeros(3,bool),np.ones(3,bool)]
        values=[np.arange(3.),np.ones(3),np.arange(3.),np.arange(3.)]
        a,b,c,d=cost_intervals(values,masks,draws)
        self.assertEqual(a,[.5,None,None])
        self.assertEqual(b,[1.,None,None])
        self.assertEqual(c,[None,None,None])
        self.assertLess(d[1],1.)
        self.assertGreater(d[2],1.)

if __name__=='__main__': unittest.main()
