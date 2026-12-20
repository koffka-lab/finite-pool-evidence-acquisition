"""Tests on throwaway worlds, independent of the 64 scored inputs."""
import unittest
from run import *
from analyze import audit,paired_intervals
from ppat_pilot import memoized_ppat

class Tests(unittest.TestCase):
    def setUp(self):
        X,p,menu,y,h,_=core.make_world(405020,defaults())
        self.X=X
        self.menu=menu
        self.y=y
        self.fresh=lambda:core.PaidEvidenceStore(menu,X,y,h[0],seed=405020)
        self.c=np.r_[menu.gold_prices[0],menu.prices[0]]
    def test_provider_map(self):
        a,b=self.fresh(),self.fresh()
        ids=np.arange(31)
        outcome=observer(a,0,np.inf)(ids,np.arange(5))
        raw=[b.gold(0,ids)]+[b.tools(0,ids,k).outcomes for k in range(4)]
        expected=np.column_stack([(r==0) if j==1 else r<3 for j,r in enumerate(raw)])
        np.testing.assert_array_equal(outcome,expected*self.X[0][ids,0,None])
        self.assertAlmostEqual(a.total_cost,self.c.sum()*len(ids))
    def test_transaction(self):
        a=self.fresh()
        buy=observer(a,0,self.c[0])
        with self.assertRaises(ValueError):buy([0],[0,1])
        with self.assertRaises(ValueError):buy([0,0],[1])
        with self.assertRaises(ValueError):buy([-1],[1])
        with self.assertRaises(ValueError):buy([1],[5])
        self.assertEqual(a.total_cost,0)
        buy([0],[0])
        with self.assertRaises(ValueError):buy([0],[0])
        self.assertAlmostEqual(a.total_cost,self.c[0])
    def test_normalized_intercept(self):
        x=self.X[0]
        m=self.menu.coarse[:,self.y[0]]@x/len(x)
        self.assertAlmostEqual(m[0,0],(x[:,0]*(self.y[0]<3)).mean())
        self.assertGreater(np.std(x[:,0]),0)
    def test_ppat_pure_kernel_cache(self):
        rng=np.random.default_rng(80)
        v=rng.random((90,2))
        x=rng.random((90,3))
        buy=lambda ids,s:v[np.ix_(ids,s)]
        cached=memoized_ppat()
        for cap in [.10,.25]:
            args=(x,buy,np.array([40.,1.]),cap*40*len(x),np.arange(4),119)
            self.assertEqual(cached(*args),methods.ppat(*args))
    def test_paired_contrast(self):
        d=np.array([[-1.,.1],[1.,.1],[0.,.1],[2.,.1]])
        c,ci=paired_intervals(d,draws=1000)
        self.assertTrue(np.isnan(ci[1]).all())
        self.assertLess(ci[0,0],c[0])
        self.assertGreater(ci[0,1],c[0])
        self.assertEqual(c[0],.5)

if __name__=='__main__':unittest.main()
