"""Deterministic checks independent of the study outcomes. Run as a script."""
import itertools
import json
import unittest
import numpy as np
import methods as m


class Instrument:
    def __init__(self, source):
        self.source = source
        self.observed = np.zeros(source.shape,dtype=bool)

    def __call__(self,rows,cols):
        if len(np.unique(rows))!=len(rows) or len(np.unique(cols))!=len(cols):
            raise AssertionError("Duplicate cell requested in batch")
        idx = np.ix_(rows,cols)
        if self.observed[idx].any():
            raise AssertionError("Duplicate request")
        self.observed[idx] = True
        return self.source[idx].copy()


class TestAllocation(unittest.TestCase):
    def test_multippi_diagonal_case(self):
        cost = np.array([40.,1.,2.,4.])
        pat,n,lam,code = m._multi_design(np.eye(4),cost,40*17,100)
        self.assertEqual(code,0)
        self.assertEqual(n[pat[:,0]].sum(),17)
        self.assertEqual(n.sum(),17)
        np.testing.assert_allclose(lam.sum(axis=0),[1,0,0,0],atol=1e-12)

    def test_multippi_gls_matches_independent_block_form(self):
        rng = np.random.default_rng(884512)
        for k in (4,5):
            costs = np.array([40.,1.,2.,4.,5.])[:k]
            z = rng.normal(size=(36,1))+rng.normal(size=(36,k))*.22
            cov = m._covariance(z[:,:,None])
            pat,n,lam,code = m._multi_design(cov,costs,1000,95)
            self.assertEqual(code,0)
            self.assertEqual(len(pat),2**k-1)
            self.assertLessEqual(n.sum(),95)
            self.assertLessEqual(n@(pat@costs),1000)
            self.assertGreater(np.count_nonzero(n),1)
            self.assertTrue(np.all(lam[~pat]==0))
            # Distinct estimator parameterization. Stack all nonzero pattern
            # means, solve GLS by the block-constrained KKT system.
            rows = np.flatnonzero(n)
            H = np.vstack([np.eye(k)[pat[j]] for j in rows])
            sigma = np.zeros((len(H),len(H)))
            start = 0
            for j in rows:
                ix = np.flatnonzero(pat[j])
                stop = start + len(ix)
                sigma[start:stop,start:stop] = cov[np.ix_(ix,ix)]/n[j]
                start = stop
            # Omit coordinates never observed by the chosen integer design.
            A = H[:,H.any(axis=0)]
            d = A.shape[1]
            K = np.block([[sigma,A],[A.T,np.zeros((d,d))]])
            rhs = np.r_[np.zeros(len(A)),np.eye(d)[0]]
            beta = np.linalg.solve(K,rhs)[:len(A)]
            np.testing.assert_allclose(beta,lam[rows][pat[rows]],atol=1e-10)

    def test_multiplier_equals_brute_route(self):
        r = np.array([[.01,.009,.05],[.2,.03,.002],[.08,.03,.004]])
        costs = np.array([1.,2.,3.])
        route,pi = m._bisect_route(r,costs,40.,42.)
        self.assertTrue((pi>0).all() and (pi<=1).all())
        actual = sum(costs[j]+40*pi[i,j] for i,j in enumerate(route))
        self.assertLessEqual(actual,42.+1e-8)
        ij = np.argwhere(pi<1.)[0]
        mu = r[tuple(ij)]/(40*pi[tuple(ij)]**2)
        objective = lambda a: sum(r[i,j]*(1/pi[i,j]-1)+mu*(costs[j]+40*pi[i,j])
                                  for i,j in enumerate(a))
        best = min(map(objective,itertools.product(range(3),repeat=3)))
        self.assertAlmostEqual(best,objective(route),places=10)

    def test_systematic_exact_inclusion_marginals(self):
        # Enumerate every offset interval at which the selected set changes.
        pi = m._fixed_pi(np.array([2.,.3,1.,.1,1.7,.8]), 4)
        self.assertTrue((pi>0).all() and (pi<=1.).all())
        self.assertAlmostEqual(pi.sum(),4.)
        order = np.array([5,2,4,1,0,3])
        breaks = np.unique(np.r_[0.,1.,np.cumsum(pi[order])%1.])
        marginal = np.zeros_like(pi)
        class Draw:
            def permutation(self,n):
                return order
            def random(self):
                return u
        for a,b in zip(breaks,breaks[1:]):
            if b-a<1e-12:
                continue
            u = (a+b)/2
            take = m._systematic(pi,Draw())
            self.assertEqual(len(np.unique(take)),4)
            marginal[take] += b-a
        np.testing.assert_allclose(pi,marginal,atol=1e-12)

    def test_ppat_exact_expectation_adaptive_without_replacement(self):
        # Enumerate all ordered paths under a nonuniform proposal depending
        # on earlier labels. Every query has positive conditional probability.
        y = np.array([1.,-.8,.3,.12,1.7])
        proxy = np.array([1.,-.7,0.,0.,.25])
        residual = y-.5*(proxy-proxy.mean())
        N = len(y)
        for M in (1,3,5):
            total,mass = 0.,0.
            for path in itertools.permutations(range(N),M):
                p,partial,obs = 1.,0.,0.
                avail = np.ones(N,dtype=bool)
                for t,i in enumerate(path,1):
                    q = avail*(.1+(obs-proxy)**2)
                    q /= q.sum()
                    p *= q[i]
                    partial += m._lure_weight(N,M,t,q[i])*residual[i]/M
                    obs += y[i]
                    avail[i] = False
                total += p*partial
                mass += p
            self.assertAlmostEqual(mass,1.,places=12)
            self.assertAlmostEqual(total,y.mean(),places=12)

    def test_ledgers_reproducibility_and_degenerate_inputs(self):
        for k in (4,5):
            c = np.array([40.,1.,2.,4.,5.])[:k]
            for flag in ("zero","one","random"):
                rng = np.random.default_rng(1290)
                X = rng.normal(size=(146,6))
                y = (X[:,0]>0).astype(float)
                v = np.column_stack([y,y[:,None]+rng.normal(size=(len(X),k-1))*.2])
                if flag!="random":
                    X.fill(0.)
                    v.fill(float(flag=="one"))
                pilot = rng.choice(len(X),15,replace=False)
                for f in (m.multippi,m.amppi,m.ppat):
                    for b in (.25,.40,.60):
                        allowed = int(len(X)*c[0]*b)
                        args=(c,allowed,pilot,12124)
                        book = Instrument(v)
                        value,diagnostics = f(X,book,*args)
                        self.assertTrue(book.observed[pilot].all())
                        self.assertLessEqual(book.observed.sum(axis=0)@c,allowed)
                        self.assertTrue(np.isfinite(value))
                        json.dumps(diagnostics,allow_nan=False)
                        if flag!="random":
                            self.assertAlmostEqual(value,float(flag=="one"),places=10)
                        else:
                            # Changing responses never accessed cannot affect
                            # decisions, spent cells or the final estimate.
                            alt = np.where(book.observed,v,1e6)
                            check = Instrument(alt)
                            other,meta = f(X,check,*args)
                            self.assertEqual(value,other)
                            self.assertEqual(diagnostics,meta)
                            np.testing.assert_array_equal(book.observed,check.observed)

    def test_refuse_infeasible_before_any_purchase(self):
        for f in (m.multippi,m.amppi,m.ppat):
            book = Instrument(np.ones((12,4)))
            with self.assertRaises(ValueError):
                f(np.zeros((12,2)),book,[40,1,2,4],90,[0,1],42)
            self.assertFalse(book.observed.any())


if __name__ == '__main__':
    unittest.main(verbosity=2)
