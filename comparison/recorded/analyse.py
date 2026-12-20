"""Recompute tables, simultaneous paired comparisons and coverage audit."""
from pathlib import Path
import pandas as pd
import numpy as np
import gzip, json, argparse
from verification import verify,encode,limits,EPS
from study import HERE,DRAWS,START
from pools import pools

def read(path):
    with gzip.open(path) as f:
        yield from map(json.loads,f)

def load(primary,secondary,dual):
    datasets,receipt=pools()
    if json.loads((primary/'input_check.json').read_text())!=receipt:raise ValueError('Input provenance')
    ids=['task','view','bank','cap','seed','method']
    def key(r):return tuple(r[k] for k in ids)
    results=[];checks=[]
    for i in range(DRAWS):
        fname=f'draw_{i:02}.jsonl.gz'
        rows={key(r):r for r in read(primary/fname)}
        audits={}
        for a in read(secondary/fname):
            k=key(a)
            if 'pilot_sensitivity' in a:rows[k]=a.pop('pilot_sensitivity')
            audits[k]={x:y for x,y in a.items() if x not in ids}
        for a in read(dual/fname):
            k=key(a['run'])
            rows[k]=a['run'];audits[k]=a['audit']
        if len(rows)!=396 or rows.keys()!=audits.keys():raise ValueError('Incomplete draw block')
        for k,r in rows.items():
            v=verify(r,datasets)
            if encode(v)!=encode(audits[k]):raise ValueError('Independent ledger mismatch')
            base={a:r[a] for a in ids}
            details=r['details']
            if r['seed']!=START+i:raise ValueError('Unpaired draw')
            results.append(dict(**base,kind=r['kind'],cpu=r['cpu'],spent=r['spent'],gold=r['counts'][0],
               proxy_calls=sum(r['counts'][1:]),cost_from_training=4600+r['spent'],budget=r['budget'],
               loss=r['loss'],signed_error=100*(v['locked_estimate']-v['truth']),
               scalar_estimate=v['locked_estimate'],truth=v['truth'],
               accepted=r.get('accepted'),wrong_accepted=r.get('wrong_accepted'),
               unresolved=r.get('abstained'),unverified_error=r.get('unverified_errors'),
               gate_status=details.get('gate_status'),solver_status=details.get('slsqp_status'),
               gap=details.get('gap'),valid=details.get('valid')))
            for eps,stat in v['results'].items():
                checks.append(dict(**base,epsilon=eps,success=int(stat['success']),
                   tariff=stat['tariff'],followup=stat['sample'],
                   misses=int(stat['success'] and abs(v['locked_estimate']-v['truth'])>eps+1e-12),
                   radius=stat['radius'],estimate=v['locked_estimate'],truth=v['truth']))
    return pd.DataFrame(results),pd.DataFrame(checks)

def analyse(primary,secondary,dual,out):
    df,a=load(primary,secondary,dual)
    out.mkdir(parents=True,exist_ok=False)
    def save(frame,p):
        frame.to_csv(out/(p+'.csv'),float_format='%.11g',index=False)
    save(df,'requests'); save(a,'verification')
    if len(df)!=6336 or len(a)!=19008 or (df.spent>df.budget).any() or (a.tariff>4380).any():
        raise ValueError('Contract violation')
    g=['kind','method','cap']
    summary=df.groupby(g).agg(n=('seed','size'),mean_loss=('loss','mean'),spent=('spent','mean'),
         gold=('gold','mean'),unverified_error=('unverified_error','mean'),cpu=('cpu','mean'),
         rmse_pp=('signed_error',lambda b:np.sqrt((b*b).mean())),bias_pp=('signed_error','mean')).reset_index()
    save(summary,'primary')
    save(df.groupby(g+['task','view','bank']).agg(loss=('loss','mean'),spent=('spent','mean'),
                       gold=('gold','mean')).reset_index(),'by_panel')
    gates=df[df.method.isin(['salient','calm_ts'])].copy()
    gates['closed']=gates.gate_status=='insufficient_errors'
    gates=gates.groupby(['method','cap']).agg(accepted=('accepted','sum'),wrong=('wrong_accepted','sum'),
        unresolved=('unresolved','sum'),gold=('gold','sum'),closed=('closed','sum')).reset_index()
    gates['selective_error_pct']=100*gates.wrong/gates.accepted.replace(0,np.nan)
    if not (gates.accepted+gates.unresolved+gates.gold==192*146).all():raise ValueError('partition')
    save(gates,'selection')
    series=a.groupby(['method','epsilon','cap']).agg(returns=('success','sum'),misses=('misses','sum'),
            n=('success','size'),cost=('tariff','mean'),mean_new_gold=('followup','mean')).reset_index()
    save(series,'certificate')
    keys=['seed','task','view','bank','cap','epsilon']
    pair=a.merge(a[a.method=='calibrated'][keys+['success','tariff']],on=keys,suffixes=('','_base'),validate='many_to_one')
    pair['joint']=(pair.success*pair.success_base).astype(bool)
    pair['diff']=(pair.tariff-pair.tariff_base).where(pair.joint)
    save(pair.groupby(['method','epsilon','cap']).agg(both=('joint','sum'),difference=('diff','mean')).reset_index(),'joint_cost')
    # Paired complete draws preserve dependence across tasks, views, caps and banks.
    ix=np.random.default_rng(28122026).integers(0,DRAWS,size=(20000,DRAWS))
    result=[]
    for kind,base in [('estimation','calibrated'),('labeling','uncertainty_verify')]:
        d=df[df.kind==kind].groupby(['seed','cap','method']).loss.mean().unstack()
        mat=d.subtract(d[base],axis=0).drop(columns=base).unstack('cap')
        x=mat.values; point=x.mean(0)
        if x.shape[0]!=DRAWS or not np.isfinite(x).all():raise ValueError('missing outcome')
        boot=x[ix].mean(1);se=boot.std(axis=0,ddof=1)
        ok=se>1e-14
        q=np.quantile(np.abs((boot[:,ok]-point[ok])/se[ok]).max(1),.95)
        for j,(method,cap) in enumerate(mat.columns):
            result.append(dict(kind=kind,method=method,cap=cap,base=base,
                     difference=point[j],lower=point[j]-se[j]*q if ok[j] else None,
                     upper=point[j]+se[j]*q if ok[j] else None))
    save(pd.DataFrame(result),'contrasts')
    orig=df[df.method=='multippi']
    val=df[df.method=='multippi_dual']
    dif=orig.merge(val,on=['task','view','bank','cap','seed'],validate='one_to_one')
    info=dict(requests=len(df),main=5184,followup_requests=len(a),unique_draws=DRAWS,
        missed=int(a.misses.sum()),returns=int(a.success.sum()),max_cost=int(a.tariff.max()),
        initial_solver_status=orig.solver_status.astype(int).value_counts().to_dict(),
        max_dual_gap=float(val.gap.max()),dual_valid=int(val.valid.sum()),
        changed_estimates=int((abs(dif.scalar_estimate_x-dif.scalar_estimate_y)>1e-10).sum()),
        prior_bank=4600,conditional_on_existing_predictions=True)
    (out/'checks.json').write_text(json.dumps(info,indent=2))
    print(info);print(summary.round(4).to_string(index=False));print(gates.to_string(index=False))
    print(series[series.epsilon==.1].pivot(index='method',columns='cap',values='returns'))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ['records','validation','dual_results']:
        ap.add_argument('--'+k,type=Path,default=HERE/k)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    analyse(a.records,a.validation,a.dual_results,a.output)

