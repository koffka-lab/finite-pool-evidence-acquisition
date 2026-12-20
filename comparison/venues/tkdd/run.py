"""Post-evaluation DVLFC component study on paid error detection."""
import argparse, csv, gzip, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
REC=HERE.parents[1]/'recorded'
sys.path.insert(0,str(REC))
from study import (C,PILOT,START,DRAWS,FRACTIONS,acquire_oracle,pools,digest,
                   encode,init,protocol)

ARMS=('fusion','public','proxy')
BENCH=('label_uniform','uncertainty_verify','calm_ts','salient')
SEED=4103652
REPS=20000

def lock():
    return dict(recorded=protocol(),sha256=digest((HERE/'run.py').read_bytes()),
                paired=list(BENCH),methods=list(ARMS),reference='10.1145/3712605',
                design='Two standardized logistic fits, C=1, probability average. Every pilot response paid. Maximal dense prefix of increasing proxy price. Uniform residual gold sample. Correct every queried label.',
                analysis='Error across the full pool after correction. Six paired contrasts in each of three budgets. Approximate simultaneous intervals conditional on the corpus using a centered max-standardized bootstrap of complete draw blocks. Arm minus comparator in percentage points.',
                replicates=REPS,seed=SEED,
                role='Post-evaluation component study using frozen responses and established pilot draws.')

def predict(Z,ids,y):
    if len(np.unique(y))==1:
        return np.full(len(Z),float(y[0]))
    V=StandardScaler().fit_transform(Z)
    return LogisticRegression(C=1.,max_iter=500).fit(V[ids],y).predict_proba(V)[:,1]

def dual_view(X,buy,costs,budget,pilot,seed):
    """Adapt separate public and response-view fits, then fuse probabilities."""
    left=np.setdiff1d(np.arange(len(X)),pilot)
    ranked=np.argsort(costs[1:],kind='stable')+1
    room=budget-len(pilot)*costs.sum()
    k=int((len(left)*np.cumsum(costs[ranked])<=room).sum())
    if k<2:
        raise ValueError('Cannot fund two complete proxy columns')
    cols=ranked[:k]
    initial=buy(pilot,np.arange(len(costs)))
    Z=np.empty((len(X),k))
    Z[pilot]=initial[:,cols]
    Z[left]=buy(left,cols)
    count=int((room-len(left)*costs[cols].sum())//costs[0])
    added=np.random.default_rng(seed).permutation(left)[:count]
    ids=np.r_[pilot,added]
    y=np.r_[initial[:,0],buy(added,[0])[:,0]]
    a,b=predict(X,ids,y),predict(Z,ids,y)
    labels=np.vstack(((a+b)/2,a,b))>=.5
    labels[:,ids]=y.astype(bool)
    return labels.astype(int),cols

def episode(key,X,D,seed,cap):
    rng=np.random.default_rng(seed)
    pilot=rng.choice(len(X),PILOT,replace=False)
    draw=int(rng.integers(2**31))
    B=int(len(X)*C[0]*cap)
    buy,seen,calls=acquire_oracle(D,B)
    pred,cols=dual_view(X,buy,C,B,pilot,draw)
    y=D[:,0].astype(int)
    wrong=pred!=y[None,:]
    gold=seen[:,0]
    if wrong[:,gold].any() or not seen[pilot].all() or not seen[:,cols].all():
        raise AssertionError('Verification or ledger failure')
    errors=wrong.sum(axis=1)
    return dict(task=key[0],view=key[1],bank=key[2],seed=seed,cap=cap,draw=draw,
                spent=int(seen.sum(0)@C),counts=seen.sum(0).tolist(),budget=B,
                pilot=pilot.tolist(),calls=calls,hash=digest(D[seen].tobytes()),
                sources=cols.tolist(),pred=pred.tolist(),errors=errors.tolist(),
                false_pos=((pred==1)&(y==0)).sum(axis=1).tolist(),
                false_neg=((pred==0)&(y==1)).sum(axis=1).tolist(),
                system_errors=[q.sum(axis=1).tolist() for q in np.split(wrong,[45,56],axis=1)])

def key(r):
    return tuple(r[k] for k in ('task','view','bank','seed','cap'))

def run(out):
    out.mkdir(exist_ok=False,parents=True)
    t=time.monotonic()
    datasets,receipt=pools()
    count=0
    for j in range(0,DRAWS,4):
        with gzip.GzipFile(str(out/f'draws_{j:02d}.jsonl.gz'),'xb',mtime=0) as f:
            for seed in range(START+j,START+j+4):
                for name,(X,D) in datasets.items():
                    for cap in FRACTIONS:
                        f.write(encode(episode(name,X,D,seed,cap))+b'\n')
                        count+=1
    (out/'execution.json').write_bytes(encode(dict(episodes=count,inputs=receipt,
        lock_sha256=digest((HERE/'protocol.json').read_bytes()),elapsed=time.monotonic()-t)))

def checks(out):
    datasets,receipt=pools()
    execution=json.loads((out/'execution.json').read_bytes())
    assert receipt==execution['inputs'] and execution['lock_sha256']==digest((HERE/'protocol.json').read_bytes())
    rows={}
    for file in sorted(out.glob('draws_*.jsonl.gz')):
        with gzip.open(file) as f:
            for line in f:
                r=json.loads(line)
                ident=key(r)
                X,D=datasets[ident[:3]]
                assert ident not in rows and encode(r)==encode(episode(ident[:3],X,D,*ident[3:]))
                paid=np.zeros(D.shape,dtype=bool)
                for rr,cc in r['calls']:
                    idx=np.ix_(rr,cc)
                    assert not paid[idx].any()
                    paid[idx]=True
                assert paid.sum(0)@C==r['spent']<=r['budget']
                assert digest(D[paid].tobytes())==r['hash']
                assert np.array_equal(np.add(r['false_pos'],r['false_neg']),r['errors'])
                rows[ident]=r
    assert len(rows)==execution['episodes']==576
    return rows

def summarize(out):
    rows=checks(out)
    external={k:{} for k in rows}
    provenance={}
    for file in sorted((REC/'records').glob('draw_*.jsonl.gz')):
        provenance[file.name]=digest(file.read_bytes())
        with gzip.open(file) as f:
            for line in f:
                r=json.loads(line)
                m=r['method']
                if m not in BENCH: continue
                a=rows[key(r)]
                assert (m not in external[key(r)] and r['draw_seed']==a['draw']
                        and r['budget']==a['budget'] and r['spent']<=a['budget'])
                external[key(r)][m]=(r['errors'],r['spent'],r['counts'][0])
    assert all(set(v)==set(BENCH) for v in external.values())
    (out/'benchmarks.json').write_bytes(encode(provenance))
    groups={}
    for k,a in rows.items():
        arms=[(e,a['spent'],a['counts'][0]) for e in a['errors']]
        groups.setdefault((a['seed'],a['cap']),[]).append(arms+[external[k][m] for m in BENCH])
    assert all(len(g)==12 for g in groups.values())
    block=np.array([[np.mean(groups[s,c],axis=0) for c in FRACTIONS] for s in range(START,START+DRAWS)])
    score=block[:,:,:,0]*100/146
    diff=score[:,:,:1]-score[:,:,1:]
    mean=diff.mean(0)
    rng=np.random.default_rng(SEED)
    boot=diff[rng.integers(0,DRAWS,(REPS,DRAWS))].mean(1)
    se=boot.std(axis=0,ddof=1)
    keep=se>1e-12
    maxz=np.max(abs((boot-mean)[:,keep]/se[keep]),axis=1)
    q=np.quantile(maxz,.95)
    with (out/'summary.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['cap','method','n','mean_verified','mean_tariff','error_pct','fusion_minus_method_pp','lower95','upper95'])
        for i,c in enumerate(FRACTIONS):
            for j,m in enumerate(ARMS+BENCH):
                vals=block[:,i,j,:].mean(0)
                ci=['','','']
                if j:
                    mu=mean[i,j-1]
                    e=q*se[i,j-1]
                    ci=[mu,mu-e,mu+e] if keep[i,j-1] else [mu,'','']
                wr.writerow([c,m,192,vals[2],vals[1],score[:,i,j].mean(),*ci])
    print((out/'summary.csv').read_text())

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=('lock','run','analyze','check'))
    a.add_argument('--output',type=Path,default=HERE/'results')
    args=a.parse_args()
    init()
    marker=HERE/'protocol.json'
    if args.mode=='lock':
        with marker.open('x') as f: json.dump(lock(),f,sort_keys=True,indent=2)
        print(digest(marker.read_bytes()))
    else:
        if encode(lock())!=encode(json.loads(marker.read_bytes())):raise ValueError('Changed protocol')
        if args.mode=='run':run(args.output)
        if args.mode=='analyze':summarize(args.output)
        if args.mode=='check':print(f"{len(checks(args.output))} replayed and verified")
