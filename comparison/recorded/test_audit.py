"""Independent coverage, ledger, data integrity and reproducibility checks."""
import unittest
import math
import numpy as np
from study import acquire_oracle, C
from verification import limits, LOOKS, CAP, N, locked_audit
from pools import pools

class TestAudit(unittest.TestCase):
    def test_archive(self):
        pools_by_key,info=pools()
        self.assertEqual(len(pools_by_key),12)
        self.assertEqual(info['checked_metrics'],96)
        self.assertEqual(sum(d['unique'] for d in info['panels']),292)
        self.assertLess(max(info['max_discrepancy'].values()),1e-10)
        for x,d in pools_by_key.values():
            self.assertTrue(np.allclose(x[:,:3].sum(1),1))
            self.assertTrue(np.allclose(x[:,3:6].sum(1),1))
            self.assertTrue(np.isin(d[:,0],[0,1]).all())

    def test_ledgers(self):
        data=np.random.default_rng(17).random((12,4))
        buy,seen,log=acquire_oracle(data,42.)
        buy([0],[0,1])
        buy([0],[0,1])
        self.assertEqual((seen.sum(0)@C),41)
        with self.assertRaises(ValueError):buy([2],[1,2])
        self.assertEqual(len(log),2)
        self.assertFalse(seen[2].any())
        for rows in [[-1],[12],[0,0],[0.5]]:
            with self.assertRaises(ValueError):buy(rows,[1])
        self.assertTrue(np.array_equal(buy([1],[1]),data[1:2,1:2]))

    def test_exact_coverage(self):
        for M in range(1,26):
            for n in range(M+1):
                lo,hi=limits(M,n)
                for K in range(M+1):
                    num=sum(math.comb(K,x)*math.comb(M-K,n-x) for x in range(n+1) if not lo[x]<=K<=hi[x])
                    self.assertLessEqual(num*20*LOOKS,math.comb(M,n))

    def test_absent_truth(self):
        rng=np.random.default_rng(198)
        D=rng.integers(0,2,(N,4)).astype(float)
        perm=rng.permutation(N)
        known=dict(enumerate(D[:20,0]))
        buy,seen,_=acquire_oracle(D,CAP-800)
        a=locked_audit(.35,known,800,buy,perm)
        D[(~seen[:,0]) & (np.arange(N)>=20),0]=1-D[(~seen[:,0]) & (np.arange(N)>=20),0]
        b=locked_audit(.35,known,800,acquire_oracle(D,CAP-800)[0],perm)
        self.assertEqual(a,b)
        self.assertFalse(seen[:20].any())
        self.assertLessEqual(a['path'][-1]['tariff'],CAP)

if __name__=='__main__':unittest.main()
