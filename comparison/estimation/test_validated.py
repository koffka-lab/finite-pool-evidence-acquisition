"""Independent numerical checks for the continuous MultiPPI sensitivity."""
import unittest
import numpy as np
import validated_multi as alt
from test_methods import Instrument


def build_info(cov):
    m = alt._patterns(len(cov))
    info = []
    for mask in m:
        # Build the information matrices independently using selectors.
        R = np.eye(len(cov))[mask]
        info.append(R.T@np.linalg.solve(R@cov@R.T,R))
    return m,np.stack(info)


def achieved(info,counts):
    A = np.tensordot(counts,info,axes=(0,0))
    return 1./np.linalg.pinv(A,hermitian=True)[0,0]


class TestDual(unittest.TestCase):
    def test_exact_independent_case(self):
        for per_row in (1.,30.,60.):
            mask,info = build_info(np.diag([2.,1.,.01,3.]))
            price = mask@np.array([40,1,2,4])
            design,diagnosis = alt._dual_fit(info,price,per_row*1000,1000)
            self.assertTrue(diagnosis['valid'])
            self.assertAlmostEqual(achieved(info,design),min(1.,per_row/40.)/2.,places=7)

    def test_exact_two_source_case(self):
        # With unit variances, positive correlation r and cheap proxies, a
        # paired + proxy-only design has residual variance (1-r²)/n_pair
        # plus r²/(n_pair+n_proxy). The single-price optimum has the familiar
        # square-root allocation and beats target-only for these parameters.
        # Check it by a finite witness for the support function as well.
        r = .9
        c = np.array([40.,1.])
        cap = 2.
        pat,info = build_info(np.array([[1.,r],[r,1.]]))
        prices = pat@c
        design,d = alt._dual_fit(info,prices,cap*1000,1000)
        self.assertTrue(d['valid'])
        S = np.sqrt(40*(1-r*r))+r
        exact = cap/S**2
        w = np.array([1.,1./S])
        # alpha=exact, beta=0 satisfies each of the three constraints.
        self.assertTrue(np.all((w@info@w)<=exact*prices/cap+1e-10))
        self.assertAlmostEqual(achieved(info,design),exact,places=7)

    def test_realized_constraints_and_integer_reconstruction(self):
        rng = np.random.default_rng(736)
        for k in (4,5):
            costs = np.array([40.,1.,2.,4.]) if k==4 else np.array([40.,1.,4.,12.,24.])
            for j in range(25):
                nn = 146 if k==4 else 1024
                pc = 15 if k==4 else 32
                ratio = [.25,.40,.60][j%3] if k==4 else [.10,.25][j%2]
                cap = nn*40*ratio
                book = Instrument((rng.random((nn,1))<.35)*rng.normal(size=(nn,k)))
                X = rng.normal(size=(nn,3))
                pilot = rng.permutation(nn)[:pc]
                p,info=build_info(alt._covariance(book.source[pilot,:,None]))
                B = cap-pc*costs.sum()
                prices = p@costs
                x,d = alt._dual_fit(info,prices,B,nn-pc)
                self.assertTrue(d['valid'])
                self.assertGreaterEqual(x.min(),0.)
                self.assertLessEqual(x.sum(),1+1e-10)
                self.assertLessEqual((nn-pc)*(x@prices),B+1e-6)
                val,diag = alt.multippi(X,book,costs,cap,pilot,192881+j)
                self.assertTrue(diag['valid'])
                self.assertLessEqual(book.observed.sum(axis=0)@costs,cap+1e-8)
                self.assertTrue(np.isfinite(val))
                counts = np.array([diag['patterns'].get(str(i+1),0) for i in range(len(p))])
                total = (counts@p) + pc
                np.testing.assert_array_equal(book.observed.sum(0),total)
                # Disjoint integer patterns form a feasible continuous design.
                self.assertLessEqual(achieved(info,counts/(nn-pc)),
                                     achieved(info,x)*(1+d['gap'])+1e-6)


if __name__=='__main__':
    unittest.main(verbosity=2)
