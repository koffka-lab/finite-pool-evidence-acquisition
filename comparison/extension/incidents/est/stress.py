"""Uniform versus pilot correction, checked against both archived and new runs."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from acquire import START, DRAWS, N, C, CAPS, draw, study, pools, REC
from stats import save, intervals

STRESS = 4096


def orders(start,count):
    for seed in range(start,start+count):
        pilot,rs = draw(seed)
        rest = np.random.default_rng(rs).permutation(np.setdiff1d(np.arange(N),pilot))
        yield np.r_[pilot,rest]


def panel(X,D,ids):
    # Only the public scores, pilot gold and the paid prefix enter the estimators.
    p = study.PILOT
    z = (1-X[:,6])[ids]
    pilot = D[ids[:,:p],0]
    u = z[:,:p]-z[:,:p].mean(1,keepdims=True)
    beta = np.clip((u*pilot).sum(1)/(.25+(u*u).sum(1)),0.,1.)
    beta[np.var(pilot-beta[:,None]*z[:,:p],axis=1)>=np.var(pilot,axis=1)] = 0.
    for cap in CAPS:
        n = int(int(N*C[0]*cap)/C[0])
        y = D[ids[:,:n],0]
        a = y.mean(1)
        r = (y[:,p:]-beta[:,None]*z[:,p:n]).mean(1)
        b = (pilot.sum(1)+(N-p)*(beta*z[:,p:].mean(1)+r))/N
        yield cap,100*np.abs(np.stack([a,b],axis=1)-D[:,0].mean())


def compute(data,start,count,ref):
    ids = np.stack(list(orders(start,count)))
    scores = {(key,cap):s for key,(X,D) in data.items() for cap,s in panel(X,D,ids)}
    check = ref[ref.method.isin(['uniform','calibrated'])]
    size = study.DRAWS if start == study.START else DRAWS
    if len(check) != 2*size*len(CAPS)*len(data):
        raise ValueError('Missing matching requests')
    for r in check.itertuples():
        loss = scores[(r.task,r.view,r.bank),r.cap][r.seed-start,int(r.method=='calibrated')]
        if abs(loss-r.loss)>1e-8:
            raise ValueError('Formula mismatch')
    blocks = []
    for cap in CAPS:
        a,b = np.mean([scores[key,cap] for key in data],axis=0).T
        blocks.append(pd.DataFrame(dict(seed=np.arange(start,start+count),cap=cap,
                                       uniform=a,calibrated=b,difference=a-b)))
    return pd.concat(blocks,ignore_index=True)


def stress(data,new,out):
    original = pd.read_csv(REC/'results'/'requests.csv')
    old = compute(data,study.START,study.DRAWS,original)
    fresh = compute(data,START,STRESS,new)
    save(pd.concat([old,fresh]),out,'stress_by_seed',True)
    summaries = []
    for scores,name in [(old,'original'),(fresh,'expanded')]:
        mat = scores.pivot(index='seed',columns='cap',values='difference')
        bounds = intervals(mat)
        mean = scores.groupby('cap')[['uniform','calibrated']].mean()
        summaries.append(bounds.join(mean,on='cap').assign(sample=name))
    result = pd.concat(summaries)
    save(result,out,'stress')
    print(result[['sample','cap','uniform','calibrated','difference','mcse','lower','upper']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path,help='Completed analysis directory')
    d = parser.parse_args().out
    stress(pools()[0],pd.read_csv(d/'requests.csv.gz'),d)
