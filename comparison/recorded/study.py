"""Paid incident verification with a fresh ledger for every policy."""
from pathlib import Path
import sys, time, platform, json, gzip, argparse, hashlib, itertools, datetime
import importlib.metadata as meta
import concurrent.futures as futures
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from pools import pools, digest, SEEDS, VIEWS, TASKS
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE))
from estimation.methods import multippi, amppi, ppat
from labeling.methods import calm_ts, salient

C = np.array([40.,1.,2.,4.])
FRACTIONS=(.25,.40,.60)
PILOT=15
DRAWS=16
START=27122000

def acquire_oracle(data, budget):
    """Fresh, atomic, row-by-source receipts. Caching never buys a repeat."""
    seen=np.zeros(data.shape,bool)
    trace=[]
    def buy(rows,src):
        rows,src=np.asarray(rows),np.asarray(src)
        for ids,cap in ((rows,len(data)),(src,len(C))):
            if ids.ndim!=1 or (len(ids) and ids.dtype.kind not in 'iu') or (ids<0).any() or (ids>=cap).any() or len(set(ids))!=len(ids):
                raise ValueError('Invalid row or source')
        pair=np.ix_(rows.astype(int),src.astype(int))
        nxt=seen.copy()
        nxt[pair]=True
        if float(nxt.sum(0)@C)>budget:
            raise ValueError('Exceeded total tariff')
        if len(rows):
            trace.append([rows.tolist(),src.tolist()])
        seen[:]=nxt
        return data[pair].copy()
    return buy,seen,trace

def uniform(X,buy,costs,budget,pilot,seed):
    left=np.setdiff1d(np.arange(len(X)),pilot)
    take=np.random.default_rng(seed).permutation(left)[:int(budget/costs[0])-len(pilot)]
    gold=np.r_[pilot,take]
    y=buy(gold,[0])[:,0]
    return float(y.mean()),{'count':len(gold)}

def calibrated(X,buy,costs,budget,pilot,seed):
    """Gold calibration using the evaluated model's public uncertainty.
    The two terminal plans are unadjusted gold and a binary mean estimate
    corrected by the centered public score. Model choice uses only the pilot.
    """
    rng=np.random.default_rng(seed)
    n=len(X)
    y=buy(pilot,[0])[:,0]
    left=np.setdiff1d(np.arange(n),pilot)
    z=1-X[:,6]
    u=z[pilot]-z[pilot].mean()
    b=float(np.clip((u@y)/(.25+u@u),0.,1.))
    if np.var(y-b*z[pilot])>=np.var(y): b=0.
    m=int(budget/costs[0])-len(pilot)
    ids=rng.permutation(left)[:m]
    res=buy(ids,[0])[:,0]-b*z[ids]
    mu=(y.sum()+len(left)*(b*z[left].mean()+res.mean()))/n
    return float(mu),{'beta':b,'remaining_gold':len(ids)}

def label_uniform(X,buy,costs,budget,pilot,seed):
    left=np.setdiff1d(np.arange(len(X)),pilot)
    take=np.random.default_rng(seed).permutation(left)[:int(budget/costs[0])-len(pilot)]
    ids=np.r_[pilot,take]
    y=buy(ids,[0])[:,0]
    if len(np.unique(y))<2: pred=np.full(len(X),int(y[0]))
    else:
        Z=StandardScaler().fit_transform(X)
        pred=LogisticRegression(C=1.,max_iter=500).fit(Z[ids],y).predict(Z).astype(int)
    pred[ids]=y
    return pred,{}

def uncertainty_verify(X,buy,costs,budget,pilot,seed):
    """Audit the least confident decisions on a pilot-adjusted error scale."""
    y=buy(pilot,[0])[:,0]
    left=np.setdiff1d(np.arange(len(X)),pilot)
    base=1-X[:,6]
    # Smoothed global shift, fitted using paid cases.
    shift=(y-base[pilot]).sum()/(len(pilot)+5)
    probability=np.clip(base+shift,0,1)
    remaining=int(budget/costs[0])-len(pilot)
    select=left[np.argsort(abs(probability[left]-.5),kind='stable')[:remaining]]
    pred=(probability>=.5).astype(int)
    pred[pilot]=y
    pred[select]=buy(select,[0])[:,0]
    return pred,{'shift':float(shift)}

EST=(uniform,calibrated,multippi,amppi,ppat)
LABEL=(label_uniform,uncertainty_verify,calm_ts,salient)

def encode(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()

def protocol():
    return dict(sources={str(p.relative_to(BASE)):digest(p.read_bytes()) for p in
                  [HERE/'pools.py',HERE/'study.py',BASE/'estimation/methods.py',BASE/'labeling/methods.py']},
        packages={k:meta.version(k) for k in ('numpy','scipy','scikit-learn','threadpoolctl')},
        python=platform.python_version(), costs=C.tolist(),
        fractions=FRACTIONS,draws=DRAWS,pilot=PILOT,first_draw=START,
        archived_seeds=SEEDS,views=VIEWS,tasks=TASKS,
        mean=[m.__name__ for m in EST],label=[m.__name__ for m in LABEL],
        design='Shared uniform pilot ids, no cost-free labels. Reuse same pilot and RNG seed within a paired draw across all archived panels and caps. No method can observe another method’s ledger.',
        analysis='Primary MAE in percentage points for population error estimation. Primary fraction of all decisions still wrong after verification for labeling. Report actual spend, failures, and selective gate coverage and error separately. Paired bootstrap over randomized draw indices, conditional on this fixed corpus of 146 previously evaluated incidents. No cross-dataset inference.',
        historical_cost='All arms condition on previously trained and frozen predictors from one common bank of 115 labels (4600 units per seed). Charge additional audits and optional proxy accesses. Prices are scenarios, not measured bills.')

def job(arg):
    key, frac, seed, X, data=arg
    X.setflags(write=False)
    n=len(X)
    rng=np.random.default_rng(seed)
    pilot=rng.choice(n,PILOT,replace=False)
    rng_seed=int(rng.integers(2**31))
    B=int(frac*n*C[0])
    order=rng.permutation(len(EST+LABEL))
    records=[]
    for j in order:
        method=(EST+LABEL)[j]
        buy,seen,trace=acquire_oracle(data,B)
        t=time.process_time()
        pred,info=method(X,buy,C.copy(),B,pilot.copy(),rng_seed)
        cpu=time.process_time()-t
        gold=seen[:,0]
        if not gold[pilot].all(): raise AssertionError('Missing pilot')
        out=dict(task=key[0],view=key[1],bank=key[2],cap=frac,budget=B,seed=seed,draw_seed=rng_seed,
                 method=method.__name__,spent=int(seen.sum(0)@C),counts=seen.sum(0).tolist(),
                 calls=trace,details=info,cpu=cpu,paid_hash=digest(data[seen].tobytes()))
        y=data[:,0]
        if method in EST:
            if not np.isfinite(pred): raise ArithmeticError('Nonfinite estimate')
            out.update(kind='estimation',estimate=float(pred),truth=float(y.mean()),
                       error=float(pred-y.mean()),loss=100*abs(float(pred-y.mean())))
        else:
            wrong=np.asarray(pred)!=y
            if wrong[gold].any() or not np.isin(pred,[0,1]).all(): raise ArithmeticError('Mismatch')
            by_system=[int(g.sum()) for g in np.split(wrong,[45,56])]
            out.update(kind='labeling',pred=pred.tolist(),errors=int(wrong.sum()),loss=100*float(wrong.mean()),
                       unverified_errors=100*float(wrong[~gold].mean()),errors_by_system=by_system)
            if method in (calm_ts,salient):
                if out['spent']!=info['spent'] or out['counts']!=info['source_counts']: raise ArithmeticError('Spend')
                accepted,abstain=(np.asarray(info[k],int) for k in ('accepted_indices','abstained_indices'))
                if not np.array_equal(np.sort(np.r_[np.flatnonzero(gold),accepted,abstain]),np.arange(n)):
                    raise ValueError('Coverage partition')
                out.update(accepted=len(accepted),wrong_accepted=int(wrong[accepted].sum()),abstained=len(abstain))
        records.append(encode(out))
    return b'\n'.join(records)+b'\n'

def init():
    global pool_threads
    pool_threads=threadpool_limits(limits=1)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['lock','run','smoke'])
    a.add_argument('--output',type=Path)
    a.add_argument('--workers',type=int,default=3)
    args=a.parse_args()
    lock=HERE/'protocol.json'
    if args.action=='lock':
        with lock.open('x') as f: json.dump(protocol(),f,sort_keys=True,indent=2)
        print(digest(lock.read_bytes()))
    elif args.action=='smoke':
        init()
        for b in FRACTIONS:
            tt=time.monotonic()
            d=np.random.default_rng(17).random((146,4));d[:,0]=d[:,0]>.5
            z=job((('test','test',17),b,11,np.random.default_rng(12).random((146,9)),d))
            print(b,len(z),time.monotonic()-tt,flush=True)
    else:
        if encode(protocol())!=encode(json.loads(lock.read_bytes())): raise ValueError('Study changed')
        out=args.output
        out.mkdir(parents=True,exist_ok=False)
        start=time.monotonic()
        datasets,receipt=pools()
        (out/'input_check.json').write_bytes(encode(receipt))
        jobs=[(key,b,seed,*data) for seed in range(START,START+DRAWS)
                for key,data in datasets.items() for b in FRACTIONS]
        with futures.ProcessPoolExecutor(args.workers,initializer=init) as p:
            for i, block in enumerate(p.map(job,jobs)):
                if i%36==0: f=gzip.GzipFile(str(out/f'draw_{i//36:02}.jsonl.gz'),'xb',compresslevel=5,mtime=0)
                f.write(block)
                if i%36==35:
                    f.close()
                    print(i+1,'/',len(jobs),round(time.monotonic()-start,1),flush=True)
        (out/'execution.json').write_bytes(encode(dict(workers=args.workers,elapsed=time.monotonic()-start,
           host=platform.platform(),requests=len(jobs)*len(EST+LABEL),protocol_sha256=digest(lock.read_bytes()))))
