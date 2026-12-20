"""No private cells in policy inputs and no fee leakage in DVLFC adaptation."""
import unittest
import numpy as np
from run import dual_view,acquire_oracle,C,PILOT,FRACTIONS,predict,init

class TestFusion(unittest.TestCase):
    def setUp(self):
        init()
        rng=np.random.default_rng(172)
        self.X=rng.normal(size=(146,9))
        self.D=rng.uniform(size=(146,4))
        self.D[:,0]=self.D[:,0]>.5
        self.pilot=rng.choice(146,PILOT,replace=False)

    def test_complete_bills_and_unknown_response_invariance(self):
        for f,k,m in zip(FRACTIONS,[2,3,3],[24,32,62]):
            budget=int(f*146*C[0])
            buy,mask,trace=acquire_oracle(self.D,budget)
            y,cols=dual_view(self.X,buy,C,budget,self.pilot,812)
            self.assertEqual(len(cols),k)
            self.assertEqual(mask[:,0].sum(),m)
            self.assertTrue(mask[self.pilot].all())
            self.assertTrue(mask[:,cols].all())
            self.assertTrue((y[:,mask[:,0]]==self.D[mask[:,0],0]).all())
            self.assertLess(budget-mask.sum(0)@C,40.)
            other,after,again=acquire_oracle(np.where(mask,self.D,1-self.D),budget)
            pred,_=dual_view(self.X,other,C,budget,self.pilot,812)
            self.assertEqual(trace,again)
            np.testing.assert_array_equal(after,mask)
            np.testing.assert_array_equal(pred,y)

    def test_fusion_calculation(self):
        buy,seen,calls=acquire_oracle(self.D,1460)
        y,cols=dual_view(self.X,buy,C,1460,self.pilot,812)
        ids=np.flatnonzero(seen[:,0])
        a=predict(self.X,ids,self.D[ids,0])
        b=predict(self.D[:,cols],ids,self.D[ids,0])
        left=~seen[:,0]
        np.testing.assert_array_equal(y[0,left],(a[left]+b[left])>=1.)

    def test_constant_or_missing(self):
        for label in (0,1):
            self.D[:,0]=label
            buy,*_=acquire_oracle(self.D,1460)
            y,_=dual_view(self.X,buy,C,1460,self.pilot,1812)
            self.assertTrue((y==label).all())
        buy,seen,_=acquire_oracle(self.D,720)
        with self.assertRaises(ValueError):dual_view(self.X,buy,C,720,self.pilot,1812)
        self.assertFalse(seen.any())

if __name__=='__main__':unittest.main(verbosity=2)
