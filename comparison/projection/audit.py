"""Verify all projected responses and repeat selected acquisitions with sealed tables."""
from run import (np,HERE,Path,core,defaults,SEEDS,CAPS,PILOT,methods,json,sha,freeze,enc,
    threadpool_limits,sys)
from analyze import stored
from solver_run import alternate,design as dual_design
from ppat_pilot import design as minimal_design
from collections import Counter
import argparse

def purchased(row):
    table=np.full((8,1024,5),-1,dtype=np.int16)
    def insert(i,s,ids,values):
        if min(ids)<0 or max(ids)>=1024 or len(ids)!=len(set(ids)) or (table[i,ids,s]>=0).any():
            raise ValueError('Unknown or repeated ID')
        if min(values)<0 or max(values)>=(4 if s==1 else 12): raise ValueError("Invalid code")
        table[i,ids,s]=values
    if row['method']=='ppat_minimal':
        for s,key in enumerate(['gold_receipts','family_receipts']):
            for i,items in enumerate(row[key]):
                ids,values=zip(*items)
                insert(i,s,list(ids),values)
    else:
        for i,s,ids,values in row['receipts']:
            insert(i,s,ids,values)
    return table

def sealed_client(x,menu,seed,i,arm,fraction,raw):
    """No hidden provider, truth or unpurchased inputs are available here."""
    prices=np.r_[menu.gold_prices[i],menu.prices[i]]
    if arm=='ppat_minimal': prices=prices[:2]
    seen=np.zeros_like(raw,bool)
    def buy(rows,sources):
        at=np.ix_(rows,sources)
        values=raw[at]
        if (values<0).any() or seen[at].any():
            raise ValueError('Unpurchased or repeated request')
        seen[at]=True
        first_family=np.where(np.asarray(sources)[None,:]==1,values==0,values<3)
        return first_family*x[rows,0,None]
    perm=np.random.default_rng([seed,i,762511]).permutation(len(x))
    if arm=='gold_srs':
        estimate=np.mean(buy(perm[:int(fraction*len(x))],[0]))
    else:
        fn={'ppat':methods.ppat,'multippi':methods.multippi,'amppi':methods.amppi,
            'validated':alternate.multippi,'ppat_minimal':methods.ppat}[arm]
        estimate,_=fn(x,buy,prices,fraction*len(x)*prices[0],perm[:PILOT],[seed,i,762512])
    if not np.array_equal(seen,raw>=0): raise ValueError("Purchased entries left unused")
    return estimate

def verify(directories):
    if freeze()!=json.loads((HERE/'protocol.json').read_bytes()):raise ValueError('Primary lock')
    expected=[('protocol.json',freeze()),('pilot_protocol.json',minimal_design()),
              ('solver_protocol.json',dual_design())]
    for d,(file,cfg) in zip(directories,expected,strict=True):
        lock=HERE/file
        if cfg!=json.loads(lock.read_bytes()) or sha(lock)!=json.loads((d/'manifest.json').read_bytes())['protocol_sha256']:
            raise ValueError("Protocol mismatch")
    seeds=SEEDS[::21]
    counts=Counter()
    total=0
    largest=0.
    replayed=0
    distinct=0
    for seed,*raw in zip(SEEDS,*[stored(d) for d in directories],strict=True):
        data=[json.loads(x) for x in raw]
        X,p,menu,y,h,meta=core.make_world(seed,defaults())
        for obj in data:
            if obj['seed']!=seed or meta['feature_hash']!=obj['feature_hash'] or obj['menu_sha256']!=menu.sha256:
                raise ValueError("Wrong provider")
        union=np.full((8,1024,5),-1,dtype=np.int16)
        arms=[a for obj in data for a in obj['arms']]
        if len(arms)!=12 or len(set((a['method'],a['fraction']) for a in arms))!=12:
            raise ValueError("Missing arm")
        for a in arms:
            method=a['method']
            table=purchased(a)
            used=table>=0
            if (used&(union>=0)&(table!=union)).any(): raise ValueError("Inconsistent repeat across methods")
            union[used]=table[used]
            histogram=used.sum(axis=1)
            bill=(histogram*np.column_stack((menu.gold_prices,menu.prices))).sum(axis=1)
            if (bill>a['fraction']*1024*menu.gold_prices+1e-7).any() or abs(float(bill.sum())-a['cost'])>1e-6:
                raise ValueError("Independent price mismatch")
            counts[method]+=int(used.sum())
            total+=1
            if seed in seeds:
                ans=[sealed_client(X[i],menu,seed,i,method,a['fraction'],table[i]) for i in range(8)]
                err=float(np.max(np.abs(np.asarray(ans)-a['client_estimates'])))
                if not np.isfinite(err) or err>1e-10: raise ValueError('Sealed replay mismatch')
                replayed+=1
                largest=max(largest,err)
        # Each case/source appears at most once per arm. The provider's
        # repeat-zero potentials are invariant to batch grouping and order.
        provider=core.PaidEvidenceStore(menu,X,y,h[0],seed=seed)
        for i in range(8):
            for s in range(5):
                ids=np.flatnonzero(union[i,:,s]>=0)
                if not len(ids): continue
                values=provider.gold(i,ids) if s==0 else provider.tools(i,ids,s-1).outcomes
                if not np.array_equal(values,union[i,ids,s]): raise ValueError('Provider mismatch')
                distinct+=len(ids)
        # Check the archived target by a separate scalar reduction.
        truth=float(np.mean([(x[:,0]*(labels<3)).mean() for x,labels in zip(X,y,strict=True)]))
        if abs(truth-data[0]['truth'])>1e-12:raise ValueError("Different target")
        if seed in seeds: print('Checked through',seed,flush=True)
    return dict(arms=total,worlds=len(SEEDS),paid_responses=dict(counts),total_paid_responses=sum(counts.values()),
        distinct_world_client_case_source=distinct,limited_replay_seeds=seeds,
        sealed_runs=replayed,sealed_client_estimates=replayed*8,max_abs_replay_deviation=largest,
        input_manifests={d.name:sha(d/'manifest.json') for d in directories},
        status="All response codes, prices and target values checked. The selected sealed replays used only purchased rows and public inputs.")

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    threadpool_limits(limits=1)
    info=verify([HERE/name for name in ('records','pilot_records','solver_records')])
    with args.output.open('x') as f:json.dump(info,f,indent=2,sort_keys=True)
    print(json.dumps(info))
