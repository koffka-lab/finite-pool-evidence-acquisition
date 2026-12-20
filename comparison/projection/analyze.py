"""Join the scalar runs to the separate matrix records and recompute every contrast."""
import csv, json, hashlib, argparse, lzma
from collections import Counter
from pathlib import Path
from run import HERE,ROOT,freeze,sha,enc,CAPS,FUNCTIONS,SEEDS,PILOT,np

def write_rows(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def stored(directory):
    manifest=json.loads((directory/'manifest.json').read_bytes())
    for key,digest in sorted(manifest['files'].items()):
        path=directory/key
        if sha(path)!=digest: raise ValueError(f"Failed hash: {path}")
        if key.endswith('.jsonl.xz'):
            with lzma.open(path,'rb') as f:
                yield from f

def controller(directory,follow=False):
    # Verify the parent comparison's own 20-line per-world layout and hashes.
    import time
    def wait(path):
        while not path.is_file():
            if not follow: raise FileNotFoundError(path)
            time.sleep(3)
    def matrix_rows():
        for k in range(0,64,8):
            path=directory/f'worlds_{k+1:02d}_{k+8:02d}.jsonl.xz'
            successor=directory/(f'worlds_{k+9:02d}_{k+16:02d}.jsonl.xz' if k<56 else 'manifest.json')
            # The packer closes each archive before opening its successor.
            wait(successor)
            files[path.name]=sha(path)
            with lzma.open(path,'rb') as f:
                yield from f
            if follow: print('Joined',k+8,'matrix records',flush=True)
    files={}
    worlds={}
    lines=iter(matrix_rows())
    for line in lines:
        raw=[line]+[next(lines) for _ in range(19)]
        meta=json.loads(line)
        seed=str(meta['seed'])
        worlds[seed]=hashlib.sha256(b''.join(raw)).hexdigest()
        rows=[json.loads(r) for r in raw[1:-1] if b'"arm":"adaptive"' in r and b'"task":"coarse"' in r]
        candidate=[a for a in rows if a['epsilon']==.10]
        if len(candidate)!=1: raise ValueError("Expected one projected controller")
        yield meta,candidate[0]
    files['execution.json']=sha(directory/'execution.json')
    if json.loads((directory/'manifest.json').read_bytes())!=dict(worlds=worlds,files=files):
        raise ValueError('Controller archive mismatch')

def audit(a,seed):
    # Independent paid-source/case recount, including pilot and monetary units.
    counts=np.zeros((8,5),dtype=int)
    by_source=np.zeros((8,5,1024),dtype=bool)
    for i,s,ids,values in a["receipts"]:
        if not (0<=i<8 and 0<=s<5 and 0<=min(ids)<=max(ids)<1024):
            raise ValueError("Unavailable action")
        if len(set(ids))!=len(ids) or len(values)!=len(ids) or by_source[i,s,ids].any():
            raise ValueError('Repeated or incomplete paid observation')
        if min(values)<0 or max(values)>=(4 if s==1 else 12): raise ValueError("Unexpected category")
        by_source[i,s,ids]=True
        counts[i,s]+=len(ids)
    if not np.array_equal(counts,a['purchases']) or counts[:,0].sum()!=a['gold'] or counts[:,1:].sum()!=a['weak']:
        raise ValueError('Receipt count mismatch')
    if a['method']!='gold_srs':
        for i in range(8):
            pilot=np.random.default_rng([seed,i,762511]).permutation(1024)[:PILOT]
            if not by_source[i,:,pilot].all(): raise ValueError("Incomplete pilot")
    elif counts[:,1:].sum()!=0: raise ValueError("Gold purchased proxy observations")
    # Price multipliers cancel in the ratio for each client.
    if ((counts@np.array([40,1,4,12,24]))>a["fraction"]*40*1024+1e-7).any():
        raise ValueError("Client cap")
    if a['cost']>a['fraction']*a['census']+1e-7: raise ValueError('Global cap')
    if abs(np.mean(a['client_estimates'])-a['estimate'])>1e-10: raise ValueError('Aggregation')

def arm(seed,truth,name,cap,cost,census,est,gold,weak,cpu,wall):
    delta=None if est is None else est-truth
    return dict(seed=seed,method=name,cap=cap,cost=cost,census=census,
                cost_percent=100*cost/census,estimate=est,truth=truth,
                abs_error=None if delta is None else abs(delta),gold=gold,weak=weak,cpu=cpu,wall=wall)

def collect(directory,matrix,follow=False):
    observed=[]
    rows=[]
    slsqp=Counter()
    claimed=json.loads((directory/'manifest.json').read_bytes())['protocol_sha256']
    if sha(HERE/'protocol.json')!=claimed: raise ValueError('Protocol digest mismatch')
    if json.loads((HERE/'protocol.json').read_bytes())!=freeze(): raise ValueError('Source or environment mismatch')
    for (meta,original),raw in zip(controller(matrix,follow),stored(directory),strict=True):
        data=json.loads(raw)
        seed=data["seed"]
        truth=data["truth"]
        observed.append(seed)
        for key in ['seed','feature_hash','menu_sha256']:
            if data[key]!=meta[key]: raise ValueError('World mismatch')
        if original['target_hash']!=data['target_hash'] or data['target_hash']!=meta['target_hashes']['coarse']:
            raise ValueError("Different population target")
        census=original['census']
        est=original['moment'][0][0] if original['success'] else None
        if est is not None and abs(est-truth)>original['actual_error']+1e-10:
            raise ValueError('Scalar error exceeds Frobenius norm')
        rows.append(arm(seed,truth,'adaptive',.25,original['total_cost'],census,est,
                    original['gold_count_total'],original['tool_count_total'],original['cpu_seconds'],
                    original['wall_seconds']))
        keys=set()
        for a in data['arms']:
            if a['seed']!=seed or abs(a['census']-census)>1e-7: raise ValueError("Census mismatch")
            audit(a,seed)
            if a['method']=='multippi':
                slsqp.update(i['slsqp_status'] for i in a['diagnostics'])
            keys.add((a['method'],a['fraction']))
            rows.append(arm(seed,truth,a['method'],a['fraction'],a['cost'],census,a['estimate'],
                        a['gold'],a['weak'],a['cpu'],a['wall']))
        if len(data['arms'])!=8 or keys!={(m,b) for m in [*FUNCTIONS,'gold_srs'] for b in CAPS}:
            raise ValueError("Incomplete comparison")
    if observed!=SEEDS:raise ValueError("Seed coverage")
    return rows,dict(slsqp)

def paired_intervals(differences,draws=20000,seed=731220872):
    raw=np.asarray(differences)
    if raw.ndim!=2 or len(raw)<2: raise ValueError("Need paired returns")
    point=raw.mean(axis=0)
    idx=np.random.default_rng(seed).integers(0,len(raw),size=(draws,len(raw)))
    boot=raw[idx].mean(axis=1)
    sd=boot.std(axis=0,ddof=1)
    active=sd>1e-14
    result=np.full((len(point),2),np.nan)
    if active.any():
        q=float(np.quantile(np.abs((boot[:,active]-point[active])/sd[active]).max(axis=1),.95))
        result[active,:]=point[active,None]+q*sd[active,None]*np.array([-1.,1.])
    return point,result

def summarize(rows):
    groups={k:[r for r in rows if (r["method"],r["cap"])==k] for k in
        [('adaptive',.25)]+[(m,b) for b in CAPS for m in ['gold_srs',*FUNCTIONS]]}
    ref=groups['adaptive',.25]
    valid=np.array([r['estimate'] is not None for r in ref])
    error=np.array([[r['abs_error'] for r in g] for g in groups.values()],float).T
    diff=error[valid,1:]-error[valid,:1]
    d,interval=paired_intervals(diff)
    table=[]
    for j,((name,c),group) in enumerate(groups.items()):
        a=error[:,j]
        def avg(field):return float(np.mean([r[field] for r in group]))
        baseline=j==0
        ci=(None,None) if baseline or np.isnan(interval[j-1]).any() else tuple(interval[j-1])
        table.append(dict(method=name,cap=c,n=len(group),returns=int(np.isfinite(a).sum()),
            tariff_percent=avg("cost_percent"),mae=float(np.nanmean(a)),rmse=float(np.sqrt(np.nanmean(a*a))),
            joint_n=len(diff),mae_minus_adaptive=None if baseline else float(d[j-1]),
            simultaneous_low=ci[0],simultaneous_high=ci[1],
            smaller_absolute_error=None if baseline else int((diff[:,j-1]<0).sum()),
            gold=avg('gold'),weak=avg('weak'),cpu=avg('cpu'),wall=avg('wall')))
    return table

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--records',type=Path,default=HERE/'records')
    p.add_argument('--matrix',type=Path,default=HERE.parent/'certified_run/records')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--follow',action='store_true',help='Wait for matrix archive closure')
    args=p.parse_args()
    rows,status=collect(args.records,args.matrix,args.follow)
    summary=summarize(rows)
    args.output.mkdir(parents=True,exist_ok=False)
    write_rows(args.output/'worlds.csv',rows)
    write_rows(args.output/'summary.csv',summary)
    (args.output/'audit.json').write_bytes(enc(dict(
        matrix_manifest=sha(args.matrix/'manifest.json'),scalar_manifest=sha(args.records/'manifest.json'),
        signed_contrast="external absolute error minus projected adaptive absolute error",
        slsqp_status_counts=status,worlds=len(SEEDS),external_calls=8*len(SEEDS),
        paid_observations=int(sum(r['gold']+r['weak'] for r in rows if r['method']!='adaptive')),
        verified=["world, feature, dictionary, complete matrix target hashes",
                 "disjoint case/source purchases, all pilot purchases, per-client and total caps",
                 "record, protocol and source digests", "projection bounded by Frobenius error on returns"])))
    print((args.output/'summary.csv').read_text())
    print('MultiPPI solver status counts:',status)
