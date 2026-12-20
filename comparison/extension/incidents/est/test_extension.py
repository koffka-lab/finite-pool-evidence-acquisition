"""Small exact coverage, matched replay and missing-response invariance tests."""
import gzip
import json
import math
import unittest

import numpy as np
import pandas as pd

from acquire import (REC,START,C,METHODS,acquire_oracle,
                     fit,pools,study)
from audit import EPS, audit, final_limits, limits
from stats import intervals


class TestExtension(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pools()[0]
        cls.key = next(iter(cls.data))
        cls.X,cls.D = cls.data[cls.key]

    def test_exact_final(self):
        for M in range(1,26):
            for n in range(M+1):
                lo,hi = final_limits(M,n)
                old_lo,old_hi = limits(M,n)
                self.assertTrue(all(c<=a<=b<=d for a,b,c,d in zip(lo,hi,old_lo,old_hi)))
                for K in range(M+1):
                    mass = [math.comb(K,x)*math.comb(M-K,n-x) for x in range(n+1)]
                    for outside in [lambda x: K<lo[x], lambda x: K>hi[x]]:
                        self.assertLessEqual(40*sum(m for x,m in enumerate(mass) if outside(x)),
                                             math.comb(M,n))

    def test_hidden_cells(self):
        for name in METHODS:
            first = fit(name,self.X,self.D,.25,START)
            buy,seen,_ = acquire_oracle(self.D,first['budget'])
            for rows,cols in first['calls']:
                buy(rows,cols)
            alt = self.D.copy()
            alt[~seen] = 1-alt[~seen]
            self.assertEqual(first,fit(name,self.X,alt,.25,START))
            for looks in [1,5]:
                rec = {}
                initial = audit(first['estimate'],seen,first['spent'],self.D,START,looks,receipt=rec)
                self.assertFalse(seen[rec['order'],0].any())
                for eps in EPS:
                    step = initial[eps]
                    paid = seen.copy()
                    paid[rec['order'][:step['sample']],0] = True
                    rip = self.D.copy()
                    rip[~paid] = 1-rip[~paid]
                    again = audit(first['estimate'],seen,first['spent'],rip,START,looks)
                    self.assertEqual(step,again[eps])
                    self.assertEqual(step['tariff'],int(paid.sum(0)@C))

    def test_fold_holdout_and_identity(self):
        r = fit('wang_crossppi',self.X,self.D,.6,START)
        records = r['details']
        for j,fold in enumerate(records['folds']):
            alt = self.D.copy()
            ids = fold['held']
            alt[ids,0] = 1-alt[ids,0]
            after = fit('wang_crossppi',self.X,alt,.6,START)
            self.assertEqual(fold,after['details']['folds'][j])
        adj = fit('finite_crossppi',self.X,self.D,.6,START)
        self.assertEqual(r['calls'],adj['calls'])
        self.assertAlmostEqual(adj['estimate'],r['estimate']-87/146*records['score_shift'],places=13)

    def test_archived_replay(self):
        # Match all eight inherited point estimators on a historical paired cell.
        sources = [REC/g/'draw_00.jsonl.gz' for g in ['records','dual_results','validation']]
        sources.append(REC.parent/'venues/icdm/results/receipts.jsonl.gz')
        found = set()
        for source in sources:
            with gzip.open(source) as f:
                for row in map(json.loads,f):
                    r = row.get('run',row.get('request',row.get('pilot_sensitivity',row)))
                    if (r['method'] not in METHODS or 'calls' not in r or r['cap']!=.25 or
                        (r['task'],r['view'],r['bank'])!=self.key or r['seed']!=study.START):
                        continue
                    now = fit(r['method'],self.X,self.D,.25,study.START)
                    for field in ['calls','counts','paid_hash','spent','draw_seed']:
                        self.assertEqual(r[field],now[field])
                    self.assertAlmostEqual(r['estimate'],now['estimate'],places=12)
                    if 'audit' in row:
                        buy,seen,_ = acquire_oracle(self.D,now['budget'])
                        for rows,cols in now['calls']:
                            buy(rows,cols)
                        old = {float(k):v for k,v in row['audit']['results'].items()}
                        self.assertEqual(old,audit(now['estimate'],seen,now['spent'],self.D,study.START,5))
                    found.add(r['method'])
        self.assertEqual(found,set(METHODS)-{'finite_crossppi'})

    def test_paired_intervals(self):
        x = pd.DataFrame(dict(x=[1.,2.,0.,1.],constant=[0.]*4))
        ci = intervals(x).set_index('index')
        self.assertTrue(np.isnan(ci.loc['constant','lower']))
        rng = np.random.default_rng(28122026)
        boot = x.x.to_numpy()[rng.integers(0,4,size=(20000,4))].mean(1)
        self.assertAlmostEqual(ci.loc['x','upper'],1+np.quantile(abs(boot-1),.95))


if __name__=='__main__':
    unittest.main()
