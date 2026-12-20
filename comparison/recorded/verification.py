"""Independent conditional validation of locked OpenRCA2 audit estimates.

No model correctness, calibration transfer or binomial population assumption
is needed. The query order is random in the previously unverified subset.
"""
import argparse, json, math, gzip, functools, time
from pathlib import Path
import numpy as np
from study import HERE, C, FRACTIONS, DRAWS, START, PILOT, encode, acquire_oracle, ppat
from pools import pools, digest
N=146
CAP=4380  # 75% of full gold
LOOKS=5
EPS=(.05,.10,.20)

@functools.lru_cache(None)
def limits(M,n):
    """Invert both exact hypergeometric tails using integer arithmetic."""
    if not 0<=n<=M: raise ValueError('sample size')
    # Each tail has size <= .05/(2*LOOKS) = 1/200.
    denom=math.comb(M,n)
    lo=[M+1]*(n+1); hi=[-1]*(n+1)
    for K in range(M+1):
        c=0
        for x in range(max(0,n+K-M),min(n,K)+1):
            v=math.comb(K,x)*math.comb(M-K,n-x)
            if (c+v)*40*LOOKS>denom and (denom-c)*40*LOOKS>denom:
                lo[x]=min(lo[x],K);hi[x]=max(hi[x],K)
            c+=v
        if c!=denom: raise ArithmeticError('mass')
    if any(a>b for a,b in zip(lo,hi)): raise ArithmeticError('empty confidence set')
    return lo,hi

def locked_audit(estimate,known,spent,buy,permutation):
    """Stop at each requested precision, sharing a path for three requests."""
    if not np.isfinite(estimate): raise ValueError('Bad point estimate')
    unknown=~np.isin(permutation,np.fromiter(known,dtype=int))
    rows=permutation[unknown]
    M=len(rows)
    possible=min(M,int((CAP-spent)//C[0]))
    if possible<0: raise ValueError('No headroom')
    grid=np.unique(np.ceil(np.arange(1,LOOKS+1)*possible/LOOKS).astype(int))
    base=int(sum(known.values()))
    old=count=0
    path=[]
    results={}
    for k in np.r_[0,grid[grid>0]]:
        k=int(k)
        if k>old:
            count+=int(buy(rows[old:k],[0]).sum())
        old=k
        lower,upper=limits(M,k)
        low,high=base+lower[count],base+upper[count]
        radius=max(estimate-low/N,high/N-estimate)
        step=dict(sample=k,observed=count,lo=low,hi=high,tariff=int(spent+k*C[0]),radius=radius)
        path.append(step)
        for eps in EPS:
            if eps not in results and (radius<=eps or k==possible):
                results[eps]=dict(step,success=bool(radius<=eps))
        if len(results)==len(EPS):break
    return dict(path=path,results=results)

def extra(datasets, seed):
    for key,(X,D) in datasets.items():
        for f in FRACTIONS:
            rng=np.random.default_rng(seed)
            pilot=rng.choice(N,PILOT,replace=False)
            rs=int(rng.integers(2**31))
            buy,seen,trace=acquire_oracle(D,int(N*C[0]*f))
            ts=time.process_time()
            mu,info=ppat(X,buy,C[:2],int(N*C[0]*f),pilot,rs)
            yield dict(task=key[0],view=key[1],bank=key[2],cap=f,seed=seed,method='ppat_lean',
                       draw_seed=rs,truth=float(D[:,0].mean()),budget=int(N*C[0]*f),
                       calls=trace,details=info,cpu=time.process_time()-ts,paid_hash=digest(D[seen].tobytes()),
                       estimate=float(mu),error=float(mu-D[:,0].mean()),loss=100*abs(float(mu-D[:,0].mean())),
                       kind='estimation',spent=int(seen.sum(0)@C),counts=seen.sum(0).tolist())

def verify(row,datasets):
    key=row['task'],row['view'],row['bank']
    X,D=datasets[key]
    B=row['budget']
    buy,seen,calls=acquire_oracle(D,B)
    known={}
    for ids,cols in row['calls']:
        values=buy(ids,cols)
        if 0 in cols: known.update(zip(ids,values[:,cols.index(0)]))
    if (calls!=row['calls'] or float(seen.sum(0)@C)!=row['spent'] or row['spent']>B
         or seen.sum(0).tolist()!=row['counts'] or digest(D[seen].tobytes())!=row['paid_hash']):
        raise ValueError('Mismatched source ledger')
    if row['kind']=='estimation':
        estimate=row['estimate']
        loss=100*abs(estimate-D[:,0].mean())
    else:
        estimate=float(np.mean(row['pred']))
        loss=100*np.mean(D[:,0]!=row['pred'])
    if abs(loss-row['loss'])>1e-10:raise ValueError('Scoring mismatch')
    # Independent of initial pilot and acquisition. Random ordering shared
    # across methods and budgets inside one draw.
    perm=np.random.default_rng([row['seed'],907152]).permutation(N)
    follow,paid,trace=acquire_oracle(D,CAP-row['spent'])
    rec=locked_audit(estimate,known,row['spent'],follow,perm)
    if (seen&paid).any() or int((seen|paid).sum(0)@C)>CAP:raise ValueError('Follow-up overlap or overspend')
    rec.update(locked_estimate=estimate,order=[r for ids,_ in trace for r in ids],
               truth=float(D[:,0].mean()),paid_hash=digest(D[paid].tobytes()))
    return rec

def freeze():
    return dict(followup='Secondary protocol specified while main experiment was running. No model fitting to outcomes. All 12 panel configurations, caps and paired draws retained.',
        pilot_sensitivity='Repeat PPAT with gold and the sole deployment proxy in its pilot.',
        original_sha256=digest((HERE/'protocol.json').read_bytes()),script_sha256=digest(Path(__file__).read_bytes()),
        requests=EPS,hard_cap=CAP,looks=LOOKS,delta=.05,conditional='Independent simple random order of previously unbought labels. Invert hypergeometric tails per look using Bonferroni. Lock estimate before verification including full completed prediction mean when applicable. A separate simulated request for each radius reuses the same ordering, charges only its own prefix and keeps failure spending.',
        summaries='Certification frequencies and realized erroneous returns. Costs on all requests and among joint successes against calibrated score correction. No theoretical comparison of model-specific guarantees.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','run'])
    p.add_argument('--input',type=Path,default=HERE/'records')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    lock=HERE/'secondary_protocol.json'
    if a.action=='freeze':
        with lock.open('x') as h:json.dump(freeze(),h,indent=2,sort_keys=True)
        print(digest(lock.read_bytes()))
    else:
        if encode(freeze())!=encode(json.loads(lock.read_bytes())):raise ValueError('Secondary study changed')
        data,_=pools()
        a.output.mkdir(parents=True,exist_ok=False)
        for i in range(DRAWS):
            path=f'draw_{i:02}.jsonl.gz'
            with gzip.open(a.input/path) as f: records=[json.loads(l) for l in f]
            if len(records)!=324:raise ValueError('Incomplete first-stage records')
            records.extend(extra(data,START+i))
            with gzip.GzipFile(str(a.output/path),'xb',mtime=0) as f:
                for r in records:
                    audit=verify(r,data)
                    obj={k:r[k] for k in ('task','view','bank','cap','seed','method')}
                    if r['method']=='ppat_lean':obj['pilot_sensitivity']=r
                    obj.update(audit)
                    f.write(encode(obj)+b'\n')
            print(i+1,flush=True)
