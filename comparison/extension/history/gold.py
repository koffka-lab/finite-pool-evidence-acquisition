"""Independent centered gold acquisition across all three historical world panels."""
import os
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import argparse, csv, gzip, hashlib, json, math, sys
from pathlib import Path
from collections import defaultdict
from statistics import mean
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'comparison/certified_run'))
from experiment import core, protocol
from run_certified_study import defaults

N=1024
I=8
SCHEDULES={'equal02':.02, 'equal025':.025, 'priced02':.02, 'once05':.05}
# A fresh design can be deferred or reused, but is drawn at most once.
J=np.arange(1,N+1)
S=np.r_[np.cumsum((1/(N-J[:-1]))**2)*(N-J[:-1])**2,0.]

def geometry(X):
    assert len(X)==I and all(len(x)==N for x in X)
    norms=np.array([np.linalg.norm(x,axis=1).max() for x in X])
    low=np.array([(x@x.T).min() for x in X])
    return norms+1.e-12, low-1.e-12

def design(k,eps,p,g,geo,mode):
    alpha=SCHEDULES[mode]
    L,b=geo
    r2=(1-1/k)*L**2
    D2=np.maximum(2*L**2,2*(1-1/k)*(L**2-b))
    ratios=[np.ones(I)]
    if mode in ('priced02','once05'):
        ratios.append(np.sqrt(min(g)/g))
    options=[]
    for w in ratios:
        # Breakpoints of n_i=ceil(t*w_i) for an integer t.
        t=np.arange(1,int(np.ceil(N/min(w)))+1)
        n=np.clip(np.ceil(t[:,None]*w).astype(int),1,N)
        V=np.sum(p**2*r2*(N-n)/(n*(N-1)),axis=1)
        T=.5*math.log(1/alpha)*np.sum(p**2*D2*S[n-1]/n**2,axis=1)
        radius=np.sqrt(V)+np.sqrt(T)
        j=int(np.flatnonzero(radius<=eps-1.e-10)[0])
        options.append((float(n[j]@g),float(radius[j]),n[j]))
    return min(options,key=lambda a:a[:2])

def panels():
    for name,path,config,selector in [
        ('initial','certified/confirmation_metrics/all_rows.json',defaults(),('policy','shared')),
        ('stopping','novelty/calibration_stopping/confirmation/all_rows.json',
         json.loads((ROOT/'novelty/calibration_stopping/protocol_frozen.json').read_text())['config'],('arm','adaptive'))]:
        by={}
        for r in json.loads((ROOT/path).read_text()):
            if r[selector[0]]==selector[1]:
                by[r['seed'],r['task'],r['epsilon'],r['epoch']]=(
                    r['success'],100*r['total_cost']/r['census_tariff'],r['actual_error'],r['target_hash'])
        yield name,config,by
    by={}
    with (ROOT/'comparison/certified_run/results/requests.csv').open() as f:
        for r in csv.DictReader(f):
            if r['policy']=='adaptive':
                by[int(r['seed']),r['task'],float(r['radius']),0]=(
                    bool(int(r['success'])),float(r['tariff_pct']),float(r['error']) if int(r['success']) else None,None)
    yield 'comparison',protocol(),by

def run():
    for name,cfg,by in panels():
        epochs=2 if name=='initial' else 1
        assert len(by)==len(cfg['confirmation_seeds'])*6*epochs
        for seed in cfg['confirmation_seeds']:
            X,p,m,y,h,meta=core.make_world(seed,cfg)
            geo=geometry(X)
            for task,C in [('coarse',m.coarse),('fine',np.eye(m.K))]:
                truth=sum(w/len(x)*C[:,z]@x for x,z,w in zip(X,y,p))
                u=np.ones((len(C),1))/len(C)
                center=sum(w*(u@x.mean(0,keepdims=True)) for w,x in zip(p,X))
                for eps in cfg['radii']:
                    s=seed+round(eps*10000)+(100000 if task=='fine' else 0)
                    for mode in SCHEDULES:
                        cost,bound,n=design(len(C),eps,p,np.asarray(m.gold_prices),geo,mode)
                        store=core.PaidEvidenceStore(m,X,y,h[0],seed=seed)
                        error=token=None
                        for e in range(epochs):
                            if e: store.advance_epoch(h[e],epoch=e)
                            original,paid,old_err,ref=by[seed,task,eps,e]
                            if ref: assert core.array_hash(truth)==ref
                            cap=cfg['cumulative_cap_fractions'][e]*meta['gold_census_tariff']
                            action='retain' if token else 'abstain'
                            if not token and cost<=cap:
                                plan=[dict(kind='single',source=-1,n=int(count),D=C-u) for count in n]
                                bought,streams=core.acquire_plan(store,p,C,plan,s)
                                token=hashlib.sha256(json.dumps(streams,sort_keys=True).encode()).hexdigest()
                                action='draw'
                                error=float(np.linalg.norm(center+bought-truth))
                                assert abs(store.total_cost-cost)<1e-6
                                assert store.resources()['new_gold_labels']==sum(n)
                            assert store.total_cost<=cap+1e-6 and bound<eps
                            yield dict(panel=name,seed=seed,task=task,epsilon=eps,epoch=e,design=mode,
                                action=action,planned_bound=bound,planned_n=' '.join(map(str,n)),
                                paid_pct=100*store.total_cost/meta['gold_census_tariff'],error=error,
                                miss=int(error is not None and error>eps),draw_sha256=token,
                                prior_return=int(original),prior_pct=paid,prior_error=old_err)

def save(out):
    out.mkdir(parents=True,exist_ok=False)
    allrows=list(run())
    assert len(allrows)==4608
    groups=defaultdict(list)
    for row in allrows:
        groups[tuple(row[k] for k in ('panel','task','epsilon','epoch','design'))].append(row)
    stats=[]
    for key,rows in groups.items():
        ret=[r for r in rows if r['action']!='abstain']
        joint=[r for r in ret if r['prior_return']]
        contrast=[r['paid_pct']-r['prior_pct'] for r in joint]
        stats.append(dict(zip(('panel','task','epsilon','epoch','design'),key))|dict(
            n=len(rows),returns=len(ret),misses=sum(r['miss'] for r in rows),
            paid_pct=mean(r['paid_pct'] for r in rows),
            error=mean(r['error'] for r in ret) if ret else None,
            prior_returns=sum(r['prior_return'] for r in rows),joint=len(joint),
            prior_paid_pct=mean(r['prior_pct'] for r in rows),
            prior_error=mean(r['prior_error'] for r in joint) if joint else None,
            cost_diff_joint=mean(contrast) if joint else None,
            gold_cheaper=sum(d < -1.e-9 for d in contrast)))
    with (out/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(stats)
    import io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(allrows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(allrows)
    (out/'requests.csv.gz').write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))
    print(len(allrows),'records,',len(groups),'cells,',sum(r['miss'] for r in allrows),'misses')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    save(ap.parse_args().output)
