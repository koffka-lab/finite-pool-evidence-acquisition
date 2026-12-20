"""Numerical and accounting checks for all 576 results and the 2,880 Platt fits."""
import gzip
import json
import unittest
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import root
from corpus import HERE, K, CLIP, C, START, pools, digest, cross_fit, wang, acquire_oracle, verify, encode
RESULTS = HERE/'results'


class CorpusTests(unittest.TestCase):
    def test_no_unauthorized_labels(self):
        rng=np.random.default_rng(42)
        X=rng.random((146,9))
        data=rng.random((146,4))
        data[:,0]=(data[:,0]>.5)
        pilot=np.arange(15)
        b,seen,_=acquire_oracle(data,1460)
        one=wang(X,b,C,1460,pilot,123)
        self.assertEqual(seen.sum(0).tolist(),[36,0,0,0])
        data[~seen]=np.nan
        b,_,_=acquire_oracle(data,1460)
        self.assertEqual(one,wang(X,b,C,1460,pilot,123))

    def test_heldout_response_excluded(self):
        p=np.linspace(.02,.98,146)
        y=(np.arange(60)%3==0).astype(float)
        ids=np.arange(60)
        _,a=cross_fit(p,ids,y,22)
        y[a['folds'][2]['held']]=1-y[a['folds'][2]['held']]
        _,b=cross_fit(p,ids,y,22)
        self.assertEqual(a['folds'][2],b['folds'][2])

    def test_constant_score(self):
        ids=np.arange(35)
        y=(ids%3==0).astype(float)
        # Equal folds and a constant score give the raw trusted mean exactly.
        pred,_=cross_fit(np.full(146,.38),ids,y,22)
        self.assertAlmostEqual(pred,float(y.mean()),places=12)

    def test_reconstruct_all(self):
        pools_by_key,receipt=pools()
        manifest=json.loads((RESULTS/'manifest.json').read_text())
        self.assertEqual(manifest['archive'],receipt['archive_sha256'])
        for name,h in manifest['outputs'].items():
            self.assertEqual(digest((RESULTS/name).read_bytes()),h)
        for name,h in manifest['sources'].items():
            self.assertEqual(digest((HERE.parents[1]/name).read_bytes()),h)
        max_delta=0.
        worst_gradient=0.
        rows=set()
        checked=0
        with gzip.open(RESULTS/'receipts.jsonl.gz') as f:
            for line in f:
                q=json.loads(line)
                r=q['request']
                key=r['task'],r['view'],r['bank']
                rows.add((*key,r['cap'],r['seed']))
                X,D=pools_by_key[key]
                self.assertEqual(encode(q['audit']),encode(verify(r,pools_by_key)))
                gold=np.array(r['calls'][0][0])
                self.assertEqual(len(gold),int(r['budget']//40))
                self.assertEqual(r['counts'],[len(gold),0,0,0])
                unknown=np.setdiff1d(np.arange(146),gold)
                z=logit(np.clip(1-X[:,6],CLIP,1-CLIP))
                discovered=[]
                pseudo_sum=0.
                residual_sum=0.
                for fold in r['details']['folds']:
                    hold=fold['held']
                    discovered.extend(hold)
                    train=np.setdiff1d(gold,hold)
                    scores=z[train]
                    y=D[train,0]
                    # Verify finite MLE, then independently solve two score equations.
                    overlap=min(max(scores[y==0])-min(scores[y==1]),max(scores[y==1])-min(scores[y==0]))
                    self.assertEqual(overlap<=0,fold['status'].startswith('separated_'))
                    center=scores.mean()
                    scale=scores.std()
                    M=np.column_stack(((scores-center)/scale,np.ones(len(y))))
                    def normal(v):
                        return (M.T@(expit(M@v)-y) + [v[0] if overlap<=0 else 0.,0.])/len(y)
                    def jac(v):
                        t=expit(M@v)
                        return (M.T @ ((t*(1-t))[:,None]*M)+np.diag([float(overlap<=0),0.]))/len(y)
                    other=root(normal,[0.,logit(y.mean())],jac=jac,method='hybr',options={'xtol':1e-11})
                    if np.max(abs(normal(other.x)))>1e-8:
                        from scipy.optimize import minimize
                        def nll(v):
                            return (np.sum(np.logaddexp(0.,M@v)-y*(M@v))+.5*v[0]**2*(overlap<=0))/len(y)
                        other=minimize(nll,[0.,0.],jac=normal,hess=jac,method='trust-exact',options={'gtol':1e-11})
                    self.assertLess(np.max(np.abs(normal(other.x))),1e-8)
                    stored=np.array([fold['slope']*scale,fold['intercept']+center*fold['slope']])
                    worst_gradient=max(worst_gradient,float(np.max(abs(normal(stored)))))
                    a,b=other.x
                    fitted=expit(a*(z-center)/scale+b)
                    residual_sum+=float((D[hold,0]-fitted[hold]).sum())
                    pseudo_sum+=float(fitted[unknown].sum())
                    checked+=1
                self.assertEqual(sorted(discovered),sorted(gold))
                alt=pseudo_sum/(K*len(unknown))+residual_sum/len(gold)
                max_delta=max(max_delta,abs(alt-r['estimate']))
        self.assertEqual(checked,2880)
        self.assertEqual(len(rows),576)
        self.assertEqual({r[-1] for r in rows},set(range(START,START+16)))
        print('Independent Platt score-equation checks',checked)
        print('Maximum absolute standardized likelihood gradient',worst_gradient)
        print('Maximum absolute change in rate from alternate solver',max_delta)
        self.assertLess(worst_gradient,1e-6)
        self.assertLess(max_delta,1e-6)


if __name__=='__main__':
    unittest.main(verbosity=2)
