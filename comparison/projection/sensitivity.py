"""Recount the PPAT sensitivity and compare with the common-pilot runs."""
import argparse, json
from analyze import HERE,Path,sha,stored,np,write_rows,enc,SEEDS,CAPS,PILOT
from ppat_pilot import design

def verify(source,reference,seed):
    fraction=source["fraction"]
    if source['seed']!=seed or source['method']!='ppat_minimal' or fraction!=reference['fraction']:
        raise ValueError('Bad sensitivity key')
    if abs(np.mean(source['client_estimates'])-source['estimate'])>1e-10:
        raise ValueError('Wrong aggregate')
    if abs(source['cost']-reference['cost'])>1e-6 or abs(source['census']-reference['census'])>1e-6:
        raise ValueError('Bills differ')
    if source['cost']>source['census']*fraction+1e-7: raise ValueError("Cap")
    count=0
    for i in range(8):
        pilot=np.random.default_rng([seed,i,762511]).permutation(1024)[:PILOT].tolist()
        labels,proxy=source['gold_receipts'][i],source['family_receipts'][i]
        if sorted(a for a,b in proxy)!=list(range(1024)): raise ValueError("Missing proxies")
        if len(set(a for a,b in labels))!=len(labels): raise ValueError("Gold identities")
        if [a for a,b in labels[:PILOT]]!=pilot or len(labels)!=int(1024*(fraction-.025)+1e-9):
            raise ValueError("Gold count")
        observed=[[],[]]
        for c,s,rows,values in reference["receipts"]:
            if c==i and s<2:
                observed[s].extend([j,v] for j,v in zip(rows,values,strict=True))
        if observed[1]!=proxy or observed[0]!=labels[:len(observed[0])]:
            raise ValueError("Shared prefix mismatch")
        if len(labels)-len(observed[0])!=PILOT: raise ValueError("Reallocated label count")
        count+=len(labels)
    if count!=source['gold'] or source['weak']!=8192: raise ValueError("Ledger mismatch")

def collect_pilot(primary,extra):
    check=json.loads((extra/'manifest.json').read_bytes())
    if check["protocol_sha256"]!=sha(HERE/'pilot_protocol.json') or design()!=json.loads((HERE/'pilot_protocol.json').read_bytes()):
        raise ValueError("Pilot lock mismatch")
    rows=[]
    for seed,raw,alt in zip(SEEDS,stored(primary),stored(extra),strict=True):
        current=json.loads(raw)
        special=json.loads(alt)
        if current['seed']!=seed or any(current[k]!=special[k] for k in ['seed','feature_hash','menu_sha256']):
            raise ValueError("Different population")
        if [a['fraction'] for a in special['arms']]!=CAPS: raise ValueError('Missing cap')
        for a in special["arms"]:
            ref,=[r for r in current['arms'] if r['method']=='ppat' and r['fraction']==a['fraction']]
            verify(a,ref,seed)
            y=current['truth']
            rows.append(dict(seed=seed,cap=a['fraction'],cost=a['cost'],census=a['census'],
                        cost_percent=100*a['cost']/a['census'],estimate=a['estimate'],truth=y,
                        abs_error=abs(y-a['estimate']),common_pilot_abs_error=abs(y-ref['estimate']),
                        gold=a['gold'],weak=a['weak']))
    return rows

def aggregate(rows):
    out=[]
    for cap in CAPS:
        cell=[r for r in rows if r['cap']==cap]
        e=np.array([r['abs_error'] for r in cell])
        common=np.array([r['common_pilot_abs_error'] for r in cell])
        out.append(dict(cap=cap,n=len(cell),mean_cost_percent=float(np.mean([r['cost_percent'] for r in cell])),
                        mae=float(e.mean()),rmse=float(np.sqrt(np.mean(e*e))),
                        common_mae=float(common.mean()),mean_difference=float((e-common).mean()),
                        reduced_absolute_error=int((e<common).sum()),
                        gold=float(np.mean([r['gold'] for r in cell])),weak=float(np.mean([r['weak'] for r in cell]))))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--records',type=Path,default=HERE/'records')
    p.add_argument('--pilot',type=Path,default=HERE/'pilot_records')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=collect_pilot(a.records,a.pilot)
    result=aggregate(rows)
    a.output.mkdir(exist_ok=False,parents=True)
    write_rows(a.output/'pilot_worlds.csv',rows)
    write_rows(a.output/'pilot_summary.csv',result)
    print((a.output/'pilot_summary.csv').read_text())
