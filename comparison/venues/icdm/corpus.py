"""OpenRCA2 adaptation of Wang et al. (ICDM 2026), Algorithm 1, lines 10-18."""
from pathlib import Path
import argparse
import gzip
import json
import sys
import platform
import importlib.metadata
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1] / 'recorded'
sys.path.insert(0, str(REC))
import study
from pools import pools, digest
from verification import verify, EPS
from study import C, DRAWS, START, FRACTIONS, PILOT, acquire_oracle, encode
K = 5
CLIP = 1e-6


def platt(x, y, stabilize=True):
    """Platt MLE with a finite slope penalty only under separation."""
    if np.ptp(y) == 0:
        # Limiting MLE for a constant response, made finite for serialization.
        return 0., float(logit(np.clip(y[0], CLIP, 1-CLIP))), 'constant_response'
    scale = float(x.std())
    if scale < 1e-12:
        return 0., float(logit(y.mean())), 'constant_score'
    # Normalize only on training data, then undo the transformation.
    X = np.column_stack(((x-x.mean())/scale, np.ones(len(x))))
    separable = (max(x[y==0]) <= min(x[y==1]) or max(x[y==1]) <= min(x[y==0]))
    # An unpenalized logistic likelihood has no finite optimum under separation.
    ridge = 1./len(y) if stabilize and separable else 0.
    def objective(v):
        eta = X @ v
        return (np.mean(np.logaddexp(0., eta) - y*eta) + .5*ridge*v[0]**2,
                X.T @ (expit(eta)-y)/len(x) + np.array([ridge*v[0],0.]))
    fit = minimize(objective, np.array([0.,logit(y.mean())]), jac=True,
                   method='L-BFGS-B', options={'maxiter':500,'gtol':1e-10,'ftol':1e-14})
    if not np.isfinite(fit.x).all() or np.max(abs(fit.jac)) > 1e-6:
        raise ArithmeticError(fit.message)
    a = fit.x[0]/scale
    status = 'converged' if fit.success else 'stationary'
    return float(a), float(fit.x[1]-a*x.mean()), ('separated_' if ridge else '')+status


def cross_fit(raw, ids, y, seed, stabilize=True):
    """Equation 20 point estimate. Only purchased response values enter."""
    if (len(ids) < K or len(ids) >= len(raw) or len(set(ids)) != len(ids) or
        len(y) != len(ids) or not np.isin(y,[0.,1.]).all() or
        (ids < 0).any() or (ids >= len(raw)).any() or not ((raw>=0)&(raw<=1)).all()):
        raise ValueError('Invalid pool or labeled row set')
    z = logit(np.clip(raw, CLIP, 1-CLIP))
    unverified = np.setdiff1d(np.arange(len(raw)), ids)
    oof = np.full(len(ids), np.nan)
    u = np.zeros(len(unverified))
    folds = []
    for held in np.array_split(np.random.default_rng([seed,123470]).permutation(len(ids)),K):
        fit = np.ones(len(ids),bool)
        fit[held] = False
        a,b,state = platt(z[ids[fit]], y[fit],stabilize)
        oof[held] = expit(a*z[ids[held]]+b)
        u += expit(a*z[unverified]+b)/K
        folds.append(dict(held=ids[held].tolist(), slope=a, intercept=b, status=state))
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete out-of-fold prediction')
    info = dict(folds=folds, unverified_mean=float(u.mean()), oof_mean=float(oof.mean()),
                gold_mean=float(y.mean()), residual=float((y-oof).mean()),
                score_shift=float(u.mean()-oof.mean()))
    return info['unverified_mean'] + info['residual'], info


def wang(X,buy,costs,budget,pilot,seed,stabilize=True):
    remaining = np.setdiff1d(np.arange(len(X)),pilot)
    n_extra = int(budget/costs[0])-len(pilot)
    if not 0 <= n_extra < len(remaining):
        raise ValueError('Budget must cover the pilot and leave unverified cases')
    ids = np.r_[pilot, np.random.default_rng(seed).permutation(remaining)[:n_extra]]
    y = buy(ids,[0])[:,0]
    return cross_fit(1-X[:,6],ids,y,seed,stabilize)


def policy_row(key,frac,seed,X,data,stabilize):
    rng = np.random.default_rng(seed)
    pilot = rng.choice(len(X), PILOT,replace=False)
    rs = int(rng.integers(2**31))
    B = int(frac*len(X)*C[0])
    buy,seen,trace = acquire_oracle(data,B)
    mu,info = wang(X,buy,C,B,pilot,rs,stabilize)
    if abs(mu-info['gold_mean']-info['score_shift'])>1e-12:
        raise ArithmeticError('Equation 26 identity failed')
    truth = float(data[:,0].mean())
    return dict(task=key[0],view=key[1],bank=key[2],cap=frac,budget=B,seed=seed,draw_seed=rs,
                method='wang_crossppi',kind='estimation',spent=int(seen.sum(0)@C),
                counts=seen.sum(0).tolist(),calls=trace,paid_hash=digest(data[seen].tobytes()),
                estimate=mu,truth=truth,error=mu-truth,loss=100*abs(mu-truth),details=info)


def paired_refs(i):
    with gzip.open(REC/'records'/f'draw_{i:02}.jsonl.gz') as f:
        return {(r['task'],r['view'],r['bank'],r['cap'],r['method']):r
                for r in map(json.loads,f) if r['method'] in ('calibrated','uniform')}


def summarize(rows,validation,out):
    def save(df,name):
        df.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    df = pd.DataFrame(rows)
    v = pd.DataFrame(validation)
    if len(df)!=576 or len(v)!=1728 or (df.spent>df.budget).any() or (v.tariff>4380).any():
        raise ValueError('Output audit')
    save(df,'requests')
    save(v,'verification')
    s = df.groupby('cap').agg(requests=('seed','size'),mae_pp=('mae','mean'),
        rmse_pp=('signed_error',lambda a: np.sqrt(np.mean(a*a))),bias_pp=('signed_error','mean'),
        calibrated_pp=('calibrated','mean'),uniform_pp=('uniform','mean'),
        gold=('gold','mean'),spent=('spent','mean'),outside=('outside','sum')).reset_index()
    save(s,'summary')
    save(df.groupby(['task','view','bank','cap'])[['mae','calibrated','uniform']].mean().reset_index(),'panels')
    save(v.groupby(['cap','radius']).agg(returns=('success','sum'),requests=('success','size'),
                    misses=('miss','sum'),mean_cost=('tariff','mean')).reset_index(),'audit_summary')
    d = df.groupby(['seed','cap'])[['mae','calibrated','uniform']].mean()
    mat = (-d[['calibrated','uniform']].subtract(d.mae,axis=0)).unstack('cap')
    x = mat.to_numpy()
    assert x.shape==(16,6) and np.isfinite(x).all()
    ix = np.random.default_rng(28122026).integers(0,DRAWS,size=(20000,DRAWS))
    boot = x[ix].mean(1)
    point = x.mean(0)
    se = boot.std(axis=0,ddof=1)
    assert (se>0).all()
    q = np.quantile(np.max(abs((boot-point)/se),axis=1),.95)
    contrasts = pd.DataFrame([dict(base=b,cap=c,difference=point[j],
        lower=point[j]-q*se[j],upper=point[j]+q*se[j]) for j,(b,c) in enumerate(mat.columns)])
    save(contrasts,'contrasts')
    print(s.to_string(index=False))
    print(contrasts.to_string(index=False))


def run(out,stabilize=True):
    data,receipt = pools()
    out.mkdir(parents=True,exist_ok=False)
    rows,validation,statuses = [],[],{}
    with threadpool_limits(limits=1), gzip.GzipFile(str(out/'receipts.jsonl.gz'),'xb',mtime=0) as f:
        for i in range(DRAWS):
            ref = paired_refs(i)
            for key,(X,D) in data.items():
                for cap in FRACTIONS:
                    r = policy_row(key,cap,START+i,X,D,stabilize)
                    base = {}
                    for method in ('calibrated','uniform'):
                        old = ref[(*key,cap,method)]
                        for field in ('spent','counts','paid_hash','seed','draw_seed','truth','budget'):
                            if old[field]!=r[field]:
                                raise ValueError('Pairing error: '+field)
                        if [j for ids,c in old['calls'] for j in ids if 0 in c] != r['calls'][0][0]:
                            raise ValueError('Row order mismatch')
                        base[method]=old['loss']
                    audit = verify(r,data)
                    f.write(encode(dict(request=r,audit=audit))+b'\n')
                    for part in r['details']['folds']:
                        k=part['status']
                        statuses[k]=statuses.get(k,0)+1
                    ix={k:r[k] for k in ('task','view','bank','cap','seed','budget','spent')}
                    rows.append(dict(**ix,**base,gold=r['counts'][0],cost_with_bank=4600+r['spent'],
                        estimate=r['estimate'],truth=r['truth'],mae=r['loss'],signed_error=100*r['error'],
                        shift=r['details']['score_shift'],outside=int(not 0<=r['estimate']<=1)))
                    for eps in EPS:
                        a=audit['results'][eps]
                        validation.append(dict(**ix,radius=eps,success=int(a['success']),
                            tariff=a['tariff'],miss=int(a['success'] and abs(r['error'])>eps+1e-12)))
    summarize(rows,validation,out)
    sources = [Path(__file__).resolve(), REC/'pools.py',REC/'study.py',REC/'verification.py',REC/'protocol.json']
    sources.extend(sorted((REC/'records').glob('draw_*.jsonl.gz')))
    manifest = dict(python=platform.python_version(),
        versions={p:importlib.metadata.version(p) for p in ('scipy','numpy','pandas','scikit-learn','threadpoolctl')},
        scope='Post hoc exploratory comparison on previously observed panels and randomizations.',
        folds=K,clip=CLIP,stabilize=stabilize,fit_status=statuses,draws=DRAWS,
        panels=len(data),paired_ledgers=len(rows)*2,archive=receipt['archive_sha256'],
        sources={str(p.relative_to(HERE.parents[1])):digest(p.read_bytes()) for p in sources},
        outputs={p.name:digest(p.read_bytes()) for p in sorted(out.iterdir())})
    (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--unpenalized',action='store_true')
    args=parser.parse_args()
    run(args.output,not args.unpenalized)
