"""PPAT sensitivity with only the pilot sources used by the estimator."""
from run import (HERE,SEEDS,CAPS,PILOT,methods,core,observer,defaults,freeze,np,sha,enc,
                 threadpool_limits,json,lzma,Path,datetime,timezone,argparse,time,platform)
import types

def design():
    return dict(primary_sha256=sha(HERE/'protocol.json'),source_sha256=sha(HERE/'ppat_pilot.py'),
                seeds=SEEDS,caps=CAPS,method='ppat_minimal',pilot=PILOT,
                delta="Restrict the paid pilot to the gold and family channels actually used by PPAT. Retain the same pilot cases, proposals, cap, prices and seeds as the common-pilot arm.",
                compute="Cache the identical deterministic public-feature and purchased-proxy kernel for the second sensitivity cap. Timing is for both runs together per client.",
                status="Additional sensitivity specified during the primary execution, before inspecting projection scores. Descriptive results only.")

def memoized_ppat():
    # The second run must pay for its own inputs before this pure operation.
    original=methods.ppat
    kernel=methods._kernel
    cache=[]
    def compute(x,y):
        if not cache: cache.append((x.copy(),y.copy(),kernel(x,y)))
        if not np.array_equal(cache[0][0],x) or not np.array_equal(cache[0][1],y):
            raise ValueError("Unexpected change to paid kernel inputs across caps")
        return cache[0][2]
    return types.FunctionType(original.__code__,{**original.__globals__,'_kernel':compute})

def sensitivity(seed):
    start=time.process_time()
    wall=time.perf_counter()
    X,p,menu,y,h,meta=core.make_world(seed,defaults())
    estimates={b:[] for b in CAPS}
    reports={b:[] for b in CAPS}
    stores={b:core.PaidEvidenceStore(menu,X,y,h[0],seed=seed) for b in CAPS}
    for i,x in enumerate(X):
        ppat=memoized_ppat()
        costs=np.array([menu.gold_prices[i],menu.prices[i,0]])
        pilot=np.random.default_rng([seed,i,762511]).permutation(len(x))[:PILOT]
        for b in CAPS:
            limit=b*len(x)*costs[0]
            buy=observer(stores[b],i,limit)
            value,info=ppat(x,buy,costs,limit,pilot,[seed,i,762512])
            if not np.isfinite(value): raise ArithmeticError("Nonfinite estimate")
            estimates[b].append(value)
            reports[b].append(info)
    runs=[]
    for b in CAPS:
        # Compact ordered receipts. Each non-gold source is always family.
        gold=[[] for _ in X]
        family=[[] for _ in X]
        for a in stores[b].ledger:
            i=a['client']
            if a['operation']=='gold':
                if a['new_ids']!=a['ids']: raise ValueError('Repeated gold')
                gold[i].extend(zip(a['ids'],a['labels']))
            else:
                if a['operation']!='tool' or a['source']!=0 or any(a['repeats']):
                    raise ValueError("Invalid family source")
                family[i].extend(zip(a['ids'],a['outcomes']))
        for i,x in enumerate(X):
            if sorted(j for j,_ in family[i])!=list(range(len(x))): raise ValueError("Not a census")
            if len(gold[i])!=int(np.floor(len(x)*(b-1/40)+1e-9)): raise ValueError("Gold count")
        r=stores[b].resources()
        expected=menu.gold_prices@np.array(list(map(len,gold)))+menu.prices[:,0]@np.array(list(map(len,family)))
        if abs(r['total_cost']-expected)>1e-6 or expected>meta['gold_census_tariff']*b+1e-7:
            raise ArithmeticError("Tariff")
        runs.append(dict(seed=seed,method="ppat_minimal",fraction=b,estimate=float(p@estimates[b]),
                    client_estimates=estimates[b],diagnostics=reports[b],cost=float(expected),
                    census=meta['gold_census_tariff'],gold=r['new_gold_labels'],weak=r['fresh_tool_calls'],
                    gold_receipts=gold,family_receipts=family))
    return dict(seed=seed,feature_hash=meta['feature_hash'],menu_sha256=menu.sha256,
            arms=runs,cpu_both=time.process_time()-start,wall_both=time.perf_counter()-wall)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','run'])
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    lock=HERE/'pilot_protocol.json'
    if a.action=='freeze':
        with lock.open('x') as f:json.dump(design(),f,sort_keys=True,indent=2)
        print(sha(lock))
        return
    if not a.output or design()!=json.loads(lock.read_bytes()) or freeze()!=json.loads((HERE/'protocol.json').read_bytes()):
        raise ValueError("Check source or design")
    threadpool_limits(limits=1)
    a.output.mkdir(exist_ok=False,parents=True)
    t=time.perf_counter()
    start=datetime.now(timezone.utc).isoformat()
    hashes={}
    for i in range(0,len(SEEDS),8):
        dst=a.output/f'pilot_{i+1:02d}_{i+8:02d}.jsonl.xz'
        with lzma.open(dst,'wb',preset=1) as f:
            for seed in SEEDS[i:i+8]:
                f.write(enc(sensitivity(seed)))
                print(seed,round(time.perf_counter()-t,1),flush=True)
        hashes[dst.name]=sha(dst)
    (a.output/'manifest.json').write_bytes(enc(dict(start_utc=start,elapsed=time.perf_counter()-t,
        end_utc=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),
        protocol_sha256=sha(lock),files=hashes)))

if __name__=='__main__':main()
