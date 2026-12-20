"""Rebuild every scalar incident summary from deterministic first-stage ledgers."""
import argparse
import csv
import gzip
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from acquire import CAPS, DRAWS, METHODS, START, REC, C, N, acquire_oracle, corpus, digest, draw, pools
from audit import EPS, CAP, audit
from pack import CHUNKS
from stats import intervals, save
from stress import stress

PANEL = ['task','view','bank']
ORDER = ['finite_crossppi','wang_crossppi','uniform','calibrated',
         'multippi','multippi_dual','amppi','ppat','ppat_lean']


def verify_cross(X, D, indices, info, rs):
    """Recompute each out-of-fold prediction from retained training coefficients."""
    ids = np.asarray(indices)
    unseen = np.setdiff1d(np.arange(N),ids)
    z = logit(np.clip(1.-X[:,6],corpus.CLIP,1.-corpus.CLIP))
    expected = np.array_split(np.random.default_rng([rs,123470]).permutation(len(ids)),corpus.K)
    hold = np.empty(len(ids))
    complement = np.zeros(len(unseen))
    for k,fold in zip(expected,info['folds'],strict=True):
        if ids[k].tolist()!=fold['held']:
            raise ValueError('Unmatched fold')
        a,b = fold['slope'],fold['intercept']
        hold[k] = expit(a*z[ids[k]]+b)
        complement += expit(a*z[unseen]+b)/corpus.K
    y = D[ids,0]
    raw = complement.mean() + (y-hold).mean()
    corrected = (y.sum() + len(unseen)*raw)/N
    if not np.allclose([y.mean(),hold.mean(),complement.mean(),raw-corrected],
                       [info['gold_mean'],info['oof_mean'],info['unverified_mean'],
                        len(ids)/N*info['score_shift']],atol=1e-12,rtol=0):
        raise ValueError('Cross-fitted components')
    return raw,corrected


def records(source):
    for j in range(CHUNKS):
        with gzip.open(source/f'ledger_{j+1}.csv.gz','rt') as f:
            yield from csv.DictReader(f)


def replay(source,data):
    runs, checks = [], []
    status = Counter()
    expected = product(range(START,START+DRAWS),data,CAPS,METHODS)
    for rid, ((seed,key,cap,name),row) in enumerate(zip(expected,records(source),strict=True)):
        if (seed,key,cap,name) != (int(row['seed']),(row['task'],row['view'],int(row['bank'])),
                                   float(row['cap']),row['method']):
            raise ValueError('Incomplete or unordered blocks')
        X,D = data[key]
        pilot,rs = draw(seed)
        budget = int(N*C[0]*cap)
        spent,est = int(row['spent']),float(row['estimate'])
        info = json.loads(row['details'])
        buy,seen,trace = acquire_oracle(D,budget)
        for rows,cols in json.loads(row['calls']):
            buy(rows,cols)
        counts = seen.sum(0)
        if (budget!=int(row['budget']) or rs!=int(row['draw_seed']) or not np.isfinite(est)
                or not seen[pilot,0].all() or counts@C!=spent or counts.tolist()!=json.loads(row['counts'])
                or digest(D[seen].tobytes()) != row['paid_hash']):
            raise ValueError('Inconsistent paid responses')
        if name in ORDER[:4]:
            order = [i for ix,cols in trace if 0 in cols for i in ix]
            if name=='uniform':
                common = order
            if order!=common or spent!=40*len(order) or len(order)!=budget//40:
                raise ValueError('Different matched purchases')
            if name=='wang_crossppi':
                raw,corrected = verify_cross(X,D,order,info,rs)
                if abs(est-raw)>1e-12:
                    raise ValueError('Raw estimate mismatch')
                folds = info['folds']
                status.update(f['status'] for f in folds)
            if name=='finite_crossppi' and (folds!=info['folds'] or abs(est-corrected)>1e-12):
                raise ValueError('Adjusted estimate mismatch')
        truth = float(D[:,0].mean())
        runs.append(dict(id=rid,task=key[0],view=key[1],bank=key[2],cap=cap,seed=seed,method=name,
                         budget=budget,spent=spent,with_bank=spent+4600,gold=counts[0],
                         proxy=counts[1:].sum(),estimate=est,truth=truth,loss=100*abs(est-truth),
                         signed=100*(est-truth),outside=int(not 0<=est<=1),
                         status=info.get('slsqp_status'),gap=info.get('gap'),valid=info.get('valid')))
        for looks in [5,1]:
            for eps,a in audit(est,seen,spent,D,seed,looks).items():
                checks.append(dict(id=rid,looks=looks,epsilon=eps,success=int(a['success']),
                                   misses=int(a['success'] and abs(est-truth)>eps+1e-12),
                                   tariff=a['tariff'],sample=a['sample'],observed=a['observed'],
                                   lo=a['lo'],hi=a['hi'],radius=a['radius']))
        if (rid+1)%5184==0:
            print(rid+1,'validated estimates',flush=True)
    return pd.DataFrame(runs),pd.DataFrame(checks),dict(status)


def analyse(df,checks,status,out):
    expected = DRAWS*12*len(CAPS)*len(METHODS)
    if (len(df)!=expected or len(checks)!=2*len(EPS)*expected or checks.tariff.max()>CAP
            or (df.budget<df.spent).any() or set(ORDER)!=set(METHODS)):
        raise ValueError('Incomplete run or overspend')
    save(df,out,'requests',True)
    for looks in [1,5]:
        save(checks[checks.looks==looks],out,f'audit_{looks}',True)
    summary = df.groupby(['method','cap']).agg(requests=('loss','size'),mae=('loss','mean'),
             bias=('signed','mean'),rmse=('signed',lambda x:np.sqrt((x*x).mean())),
             spent=('spent','mean'),gold=('gold','mean'),proxy=('proxy','mean'),outside=('outside','sum'))
    save(summary.reset_index(),out,'summary')
    save(df.groupby(['method','cap']+PANEL)[['loss','signed','spent','gold']].mean().reset_index(),out,'panels')
    print(summary.mae.unstack().round(5))
    by_seed = df.groupby(['seed','cap','method']).loss.mean().unstack()
    mat = pd.DataFrame({(m,b,c):(by_seed[m]-by_seed[b]).xs(c,level='cap')
                        for m,b in combinations(ORDER,2) for c in CAPS})
    mat.columns.names=['method','base','cap']
    cmp = intervals(mat)
    save(cmp,out,'mae_contrasts')
    print(cmp[cmp.method=='finite_crossppi'][['base','cap','difference','lower','upper']])
    a = checks.merge(df[['id','seed','cap','method']],on='id',validate='many_to_one')
    group = ['method','cap','epsilon']
    cells = a.groupby(['looks']+group).agg(requests=('id','size'),returns=('success','sum'),
          misses=('misses','sum'),spent=('tariff','mean'),extra_gold=('sample','mean'))
    save(cells.reset_index(),out,'schedule')
    totals = a.groupby(['looks','epsilon']).agg(requests=('id','size'),returns=('success','sum'),
                misses=('misses','sum'),spent=('tariff','mean'))
    print(totals)
    save(totals.reset_index(),out,'schedule_totals')
    a['return_pp'] = 100*a.success
    paired = a.pivot(index=['id','seed']+group,columns='looks',values=['success','return_pp','tariff'])
    joint = (paired['success',1]==1) & (paired['success',5]==1)
    diffs = paired.xs(1,axis=1,level='looks')-paired.xs(5,axis=1,level='looks')
    diffs['joint'] = joint
    diffs['joint_tariff'] = diffs.tariff.where(joint)
    diffs['one_only'] = diffs.success==1
    diffs['five_only'] = diffs.success==-1
    counts = diffs.groupby(group).agg(both=('joint','sum'),one_only=('one_only','sum'),
            five_only=('five_only','sum'),joint_cost_difference=('joint_tariff','mean'))
    save(counts.reset_index(),out,'joint_schedule')
    per_seed = diffs.groupby(['seed']+group)[['return_pp','tariff']].mean()
    for metric in ['return_pp','tariff']:
        save(intervals(per_seed[metric].unstack(group)),out,'schedule_'+metric+'_contrasts')
    s = df[df.method=='multippi']
    v = df[df.method=='multippi_dual']
    summary = dict(requests=len(df),paired_seeds=DRAWS,checks=len(checks),max_tariff=int(a.tariff.max()),
           statuses={int(i):int(n) for i,n in s.status.value_counts().items()},
           dual_statuses={int(i):int(n) for i,n in v.status.value_counts().items()},
           dual_valid=int(v.valid.sum()),dual_max_gap=float(v.gap.max()),
           dual_changed=int((abs(v.estimate.to_numpy()-s.estimate.to_numpy())>1e-10).sum()),
           cross_folds_per_version=status)
    (out/'checks.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
    print(summary)


def run(source,out):
    out.mkdir(parents=True,exist_ok=False)
    data,receipt = pools()
    if receipt != json.loads((REC/'records'/'input_check.json').read_text()):
        raise ValueError('Archive mismatch')
    df,checks,status = replay(source,data)
    analyse(df,checks,status,out)
    stress(data,df,out)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.source,args.out)
