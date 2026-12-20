import unittest
import numpy as np
import json, gzip
from run import (HERE, variation, align_grad, normalize, TAU, ARMS, evaluate,
                 encode, digest, pools, protocol, START, FRACTIONS)


class Checks(unittest.TestCase):
    def test_history(self):
        # Five consecutive inferences, as in the source's Fig. 3.
        h = np.array([[0,1,1,2,1],[1,1,1,1,1]]).T
        np.testing.assert_array_equal(variation(h), [3,0])

    def test_gradient(self):
        rng=np.random.default_rng(239)
        z=rng.normal(size=(7,2))
        d=normalize(rng.normal(size=z.shape))-normalize(rng.normal(size=z.shape))
        hard=rng.random(7)<.5
        def loss(v):
            a=(normalize(v)*d).sum(1)/TAU
            return (np.logaddexp(0,a)-hard*a).sum()
        grad=align_grad(z,d,hard)
        for j in range(z.size):
            change=np.zeros_like(z)
            change.flat[j]=1e-6
            diff=(loss(z+change)-loss(z-change))/2e-6
            self.assertAlmostEqual(diff, grad.flat[j], places=6)

    def test_unpurchased_invariance(self):
        rng=np.random.default_rng(122)
        x=rng.normal(size=(146,9))
        x[:,:3]=np.eye(3)[np.arange(146)%3]
        z=rng.random((146,4))
        z[:,0]=z[:,0]>.5
        for arm in ARMS:
            for b in FRACTIONS:
                r=evaluate(('fixture',),x,z,b,START,arm)
                new=1-z
                for row,src in r['calls']:
                    new[np.ix_(row,src)]=z[np.ix_(row,src)]
                r2=evaluate(('fixture',),x,new,b,START,arm)
                for k in ('calls','trace','spent','paid_hash','pred'):
                    self.assertEqual(r[k],r2[k])

    def test_saved_evidence(self):
        path=HERE/'records'
        self.assertEqual(encode(protocol()),(path/'design.json').read_bytes())
        for name,sha in json.loads((path/'hashes.json').read_text()).items():
            self.assertEqual(digest((path/name).read_bytes()), sha)
        datasets,_=pools()
        checked=set()
        for f in path.glob('*.jsonl.gz'):
            with gzip.open(f) as fp:
                for z in map(json.loads,fp):
                    key=tuple(z['panel'])
                    labels=datasets[key][1][:,0]
                    rows=np.array([r for ids,_ in z['calls'] for r in ids])
                    self.assertEqual(len(np.unique(rows)),len(rows))
                    self.assertEqual(z['spent'],40*len(rows))
                    self.assertLessEqual(z['spent'],z['budget'])
                    self.assertEqual(digest(labels[np.sort(rows)].tobytes()),z['paid_hash'])
                    wrong=labels!=z['pred']
                    self.assertFalse(wrong[rows].any())
                    self.assertEqual(wrong.sum(),z['errors'])
                    checked.add((key,z['cap'],z['seed'],z['arm']))
        self.assertEqual(len(checked),1728)


if __name__=='__main__':
    unittest.main()
