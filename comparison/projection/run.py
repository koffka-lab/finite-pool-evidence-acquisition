"""A scalar decision from the original 8-client problem, using paid observations."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import sys, hashlib, time, platform, json, lzma, argparse
from datetime import datetime, timezone
import numpy as np
import scipy
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT / "certified"))
sys.path.insert(0,str(ROOT / "comparison"))
from estimation import methods
import certified_core as core
from run_certified_study import defaults

FUNCTIONS={"multippi":methods.multippi, "amppi":methods.amppi, "ppat":methods.ppat}
SEEDS=list(range(731220001,731220065))
CAPS=[.10,.25]
PILOT=32

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def enc(d):
    return json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':')).encode()+b'\n'

def freeze():
    files=[HERE/'run.py',HERE.parent/'estimation/methods.py',
           HERE.parent/'certified_run/protocol.json',ROOT/'certified/run_certified_study.py',
           ROOT/'certified/certified_core.py',*sorted((ROOT/'certified/vendor').glob('*.py'))]
    return dict(target="Coarse M[0,0], first normalized feature times indicator of membership in the first family. Zero-based indices.",
                experiment="Additional scalar comparison on the same seeds as the 64-world first-affordability study. The matrix study was running at protocol specification. No external method receives its outcomes.",
                seeds=SEEDS, clients=8, n_per_client=1024, weights="1/8 each", caps=CAPS,
                candidates=list(FUNCTIONS)+['gold_srs'], reference="adaptive, epoch 0, coarse, epsilon 0.10, 25% global cap",
                pilot=PILOT, observation="Gold plus all four proxies for each pilot row. Each source on each case queried at most once by an external method. Uniform gold requests only gold labels.",
                costs="Original client-specific menu. Divide 10% or 25% of client census among purchases. 10% is a sensitivity at roughly the old mean expenditure, not a matching cap.",
                comparison="Absolute errors and squared errors of point estimates against finite pool. Report controller abstentions. Paired MAE contrasts only on controller returns. All eight contrasts form a single bootstrap family.",
                uncertainty="20000 paired whole-world resamples of returned cases, max absolute standardized mean difference with fixed bootstrap s.d., approximate simultaneous 95% intervals. No inference for constant contrasts.",
                resampling_seed=731220872, pilot_key=762511, method_key=762512,
                limits="No transfer of matrix error certificates to published point estimators. Only the projected controller targets the full matrix. Per-client allocation for external arms, global controller cap.",
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                source_hashes={str(f.relative_to(ROOT)):sha(f) for f in files})

def observer(store,i,cap):
    # The estimator only receives buy(), public X, prices and its cap.
    x=store.X_by_client[i]
    coarse=store.menu.coarse[0]
    costs=np.r_[store.menu.gold_prices[i],store.menu.prices[i]]
    seen=np.zeros((len(x),len(costs)),bool)
    spent=0.
    def buy(rows,sources):
        nonlocal spent
        rows=np.asarray(rows)
        sources=np.asarray(sources)
        for a,n in [(rows,len(x)),(sources,len(costs))]:
            if a.ndim!=1 or a.dtype.kind not in 'iu' or len(a)==0 or len(set(a.tolist()))!=len(a) or a.min()<0 or a.max()>=n:
                raise ValueError("Invalid purchase")
        if seen[np.ix_(rows,sources)].any(): raise ValueError("Duplicate purchase")
        next_spent=spent+len(rows)*costs[sources].sum()
        if next_spent>cap+1e-7: raise ValueError("Pathwise cap")
        seen[np.ix_(rows,sources)]=True
        spent=next_spent
        v=np.empty((len(rows),len(sources)))
        for j,s in enumerate(sources):
            if s==0:
                raw=store.gold(i,rows,phase='scalar')
            else:
                raw=store.tools(i,rows,s-1,phase='scalar').outcomes
            v[:,j]=x[rows,0]*((raw==0) if s==1 else coarse[raw])
        return v
    return buy

def query(X,p,menu,store,seed,method,fraction):
    start=time.process_time()
    wall=time.perf_counter()
    estimates=[]
    diagnostics=[]
    for i,x in enumerate(X):
        costs=np.r_[menu.gold_prices[i],menu.prices[i]]
        limit=fraction*len(x)*costs[0]
        buy=observer(store,i,limit)
        pilot=np.random.default_rng([seed,i,762511]).permutation(len(x))
        if method=='gold_srs':
            # A simple random sample shares the pilot ordering and spends the cap on gold.
            value=buy(pilot[:int(np.floor(limit/costs[0]+1e-9))],[0])[:,0].mean()
            info={}
        else:
            value,info=FUNCTIONS[method](x,buy,costs,limit,pilot[:PILOT],[seed,i,762512])
        if not np.isfinite(value): raise ArithmeticError("Nonfinite estimate")
        estimates.append(float(value))
        diagnostics.append(info)
    cpu=time.process_time()-start
    elapsed=time.perf_counter()-wall
    return dict(seed=seed,method=method,fraction=fraction,estimate=float(p@estimates),
                client_estimates=estimates,diagnostics=diagnostics,cpu=cpu,wall=elapsed)

def validate(store,entry):
    # Check costs from the observed IDs without relying on the algorithm's counts.
    m=store.menu
    costs=np.column_stack((m.gold_prices,m.prices))
    billed=np.zeros_like(costs,dtype=int)
    tariff=np.zeros(m.n_clients)
    receipts=[]
    for action in store.ledger:
        i=action['client']
        if action['operation']=='gold':
            source=0
            values=action['labels']
            if action['new_ids']!=action['ids']: raise ValueError('Reused label')
        elif action['operation']=='tool':
            source=action['source']+1
            values=action['outcomes']
            if any(action['repeats']): raise ValueError('Repeat')
        else: raise ValueError('Unexpected receipt')
        ids=action['ids']
        if len(ids)!=len(values): raise ValueError('Receipt length')
        receipts.append([i,source,ids,values])
        billed[i,source]+=len(ids)
        tariff[i]+=action['price']
    if not np.allclose((costs*billed).sum(axis=1),tariff,rtol=0,atol=1e-7):
        raise ArithmeticError('Tariff reconciliation')
    local=np.array([len(x) for x in store.X_by_client])*costs[:,0]
    if np.any(tariff>local*entry['fraction']+1e-7): raise ArithmeticError('Local cap')
    if abs(store.total_cost-tariff.sum())>1e-6: raise ArithmeticError('Global tariff')
    if entry['method']!='gold_srs' and np.min(billed)<PILOT: raise ValueError("Unpaid pilot")
    entry.update(cost=float(tariff.sum()),census=float(local.sum()),purchases=billed.tolist(),
                 gold=int(billed[:,0].sum()),weak=int(billed[:,1:].sum()),
                 cpu_definition="algorithm including queries, excluding setup, evaluation and archiving",
                 receipts=receipts)

def world(seed):
    X,p,menu,y,h,meta=core.make_world(seed,defaults())
    assert np.allclose(p,1/8) and len(X)==8 and all(len(x)==1024 for x in X)
    jobs=[(m,b) for b in CAPS for m in [*FUNCTIONS,"gold_srs"]]
    out=[]
    for k in np.random.default_rng([seed,762513]).permutation(len(jobs)):
        method,fraction=jobs[k]
        store=core.PaidEvidenceStore(menu,X,y,h[0],seed=seed)
        entry=query(X,p,menu,store,seed,method,fraction)
        validate(store,entry)
        out.append(entry)
    # The evaluator invokes the hidden labels only after all estimates are fixed.
    truth=sum(p[i]/len(x)*menu.coarse[:,y[i]]@x for i,x in enumerate(X))
    return dict(seed=seed,feature_hash=meta['feature_hash'],menu_sha256=menu.sha256,
                target_hash=core.array_hash(truth),truth=float(truth[0,0]),arms=out)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","run"])
    parser.add_argument("--output",type=Path)
    a=parser.parse_args()
    lock=HERE/'protocol.json'
    cfg=freeze()
    if a.action=='freeze':
        with lock.open('x') as f:json.dump(cfg,f,sort_keys=True,indent=2)
        print(sha(lock))
        return
    if not a.output or json.loads(lock.read_bytes())!=cfg: raise ValueError('Check lock, sources and output')
    threadpool_limits(limits=1)
    a.output.mkdir(exist_ok=False,parents=True)
    started=datetime.now(timezone.utc).isoformat()
    t0=time.perf_counter()
    checks={}
    for k in range(0,len(SEEDS),4):
        path=a.output/f'rows_{k+1:02d}_{k+4:02d}.jsonl.xz'
        with lzma.open(path,'wb',preset=1) as sink:
            for seed in SEEDS[k:k+4]:
                row=world(seed)
                sink.write(enc(row))
                print(seed,'elapsed',round(time.perf_counter()-t0,2),flush=True)
        checks[path.name]=sha(path)
    (a.output/'manifest.json').write_bytes(enc(dict(start_utc=started,elapsed=time.perf_counter()-t0,
        end_utc=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),
        protocol_sha256=sha(lock),files=checks)))

if __name__=='__main__':main()
