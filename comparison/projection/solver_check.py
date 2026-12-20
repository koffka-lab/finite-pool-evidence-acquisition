"""Evaluate all independently optimized MultiPPI designs alongside the originals."""
from analyze import HERE,Path,sha,stored,np,write_rows,enc,SEEDS,CAPS,PILOT,audit
from solver_run import design
import argparse,json

def check(primary,extra):
    m=json.loads((extra/'manifest.json').read_bytes())
    if m['protocol_sha256']!=sha(HERE/'solver_protocol.json') or design()!=json.loads((HERE/'solver_protocol.json').read_bytes()):
        raise ValueError('Different validation solver or protocol')
    rows=[]
    details=[]
    for seed,raw,alt in zip(SEEDS,stored(primary),stored(extra),strict=True):
        current,second=map(json.loads,(raw,alt))
        if current['seed']!=seed or any(current[k]!=second[k] for k in ['seed','feature_hash','menu_sha256']):
            raise ValueError('Population mismatch')
        if [a["fraction"] for a in second["arms"]]!=CAPS: raise ValueError('Missing allocations')
        for a in second['arms']:
            audit(a,seed)
            if a["method"]!="validated" or a["seed"]!=seed: raise ValueError("Method or seed")
            ref,=[r for r in current['arms'] if r['method']=='multippi' and r['fraction']==a['fraction']]
            if abs(a['census']-ref['census'])>1e-6: raise ValueError("Tariff")
            for i,(old,new) in enumerate(zip(ref['diagnostics'],a['diagnostics'],strict=True)):
                old_receipts=[r for r in ref['receipts'] if r[0]==i]
                new_receipts=[r for r in a['receipts'] if r[0]==i]
                if old_receipts[:5]!=new_receipts[:5] or min(len(r[2]) for r in new_receipts[:5])!=PILOT:
                    raise ValueError("Different pilots")
                details.append(dict(seed=seed,cap=a['fraction'],client=i,
                     primary_status=old['slsqp_status'],changed_patterns=int(old['patterns']!=new['patterns']),
                     **{k:v for k,v in new.items() if isinstance(v,(float,int,str))}))
            y=current['truth']
            rows.append(dict(seed=seed,cap=a['fraction'],cost=a['cost'],census=a['census'],
                        cost_percent=100*a['cost']/a['census'],estimate=a['estimate'],truth=y,
                        abs_error=abs(y-a['estimate']),primary_abs_error=abs(y-ref['estimate']),
                        gold=a['gold'],weak=a['weak'],cpu=a['cpu'],wall=a['wall']))
    return rows,details

def aggregate(rows,details):
    out=[]
    for cap in CAPS:
        cell=[r for r in rows if r['cap']==cap]
        design_rows=[x for x in details if x['cap']==cap]
        e=np.array([r['abs_error'] for r in cell])
        previous=np.array([r['primary_abs_error'] for r in cell])
        out.append(dict(cap=cap,n=len(cell),mean_cost_percent=float(np.mean([r['cost_percent'] for r in cell])),
                        mae=float(e.mean()),rmse=float(np.sqrt(np.mean(e*e))),
                        primary_mae=float(previous.mean()),mean_difference=float((e-previous).mean()),
                        reduced_absolute_error=int((e<previous).sum()),
                        primary_warnings=sum(r['primary_status']!=0 for r in design_rows),
                        continuous_gap_passes=sum(bool(r['valid']) for r in design_rows),
                        max_continuous_gap=max(r['gap'] for r in design_rows),
                        dual_warnings=sum(r['dual_status']!=0 for r in design_rows),
                        clients_reallocated=sum(r['changed_patterns'] for r in design_rows),
                        gold=float(np.mean([r['gold'] for r in cell])),weak=float(np.mean([r['weak'] for r in cell]))))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--records',type=Path,default=HERE/'records')
    p.add_argument('--solver',type=Path,default=HERE/'solver_records')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows,details=check(a.records,a.solver)
    result=aggregate(rows,details)
    a.output.mkdir(exist_ok=False,parents=True)
    write_rows(a.output/'solver_worlds.csv',rows)
    write_rows(a.output/'solver_clients.csv',details)
    write_rows(a.output/'solver_summary.csv',result)
    print((a.output/'solver_summary.csv').read_text())
