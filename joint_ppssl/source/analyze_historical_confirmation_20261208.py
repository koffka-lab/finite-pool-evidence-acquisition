"""Locked simultaneous analysis; observed and inferential gains are distinct."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run_historical_recycling_20261208 import ROOT,sha,jwrite
STUDY='kais_historical_recycling_confirmation_20261208'

def main():
    p=ROOT/'results'/STUDY;cfg=json.loads((p/'config.json').read_text());man=json.loads((p/'manifest.json').read_text())
    if not man['complete'] or len(cfg['seeds'])!=80:raise ValueError('All80 worlds required')
    rows=pd.DataFrame(json.loads((p/'all_rows.json').read_text()));contrasts=[];vectors=[];sensitivity=[]
    for cell in sorted(rows.cell_id.unique()):
        part=rows[rows.cell_id==cell];a=part[part.selected_role=='candidate'].set_index('seed').sort_index()
        for role in ['empirical_gold','matched_PPSSL']:
            b=part[part.selected_role==role].set_index('seed').sort_index()
            if len(a)!=80 or not a.index.equals(b.index):raise ValueError('Unpaired or incomplete world vector')
            deltaL=(a.cross_entropy-b.cross_entropy).to_numpy();deltaJ=(a.primary_J-b.primary_J).to_numpy()
            vectors.extend([deltaL,deltaJ]);r={'cell_id':cell,'reference':role,
                'candidate_recipe':a.iloc[0].recipe_id,'candidate_multiplier':None if pd.isna(a.iloc[0].multiplier) else float(a.iloc[0].multiplier),
                'candidate_rounds':int(a.iloc[0]['rounds']),'reference_rounds':int(b.iloc[0]['rounds']),
                'candidate_CE':float(a.cross_entropy.mean()),'reference_CE':float(b.cross_entropy.mean()),
                'candidate_J':float(a.primary_J.mean()),'reference_J':float(b.primary_J.mean()),
                'loss_difference':float(deltaL.mean()),'J_difference':float(deltaJ.mean()),
                'loss_paired_worlds':deltaL.tolist(),'J_paired_worlds':deltaJ.tolist()}
            for name in ['cross_entropy','primary_J','expenditure','complete_process_seconds','complete_logical_bytes','accuracy','macro_recall','macro_f1','brier','ece_10_bins']:
                d=(a[name]-b[name]).to_numpy();mean=float(d.mean());hw=float(student.ppf(.975,79)*d.std(ddof=1)/np.sqrt(80))
                r[name+'_pointwise_interval']=[mean-hw,mean+hw]
            contrasts.append(r)
            for sec in cfg['price_grid']['process_seconds']:
                for byt in cfg['price_grid']['logical_bytes']:
                    d=(a.expenditure-b.expenditure)+sec*(a.complete_process_seconds-b.complete_process_seconds)+byt*(a.complete_logical_bytes-b.complete_logical_bytes)
                    sensitivity.append({'cell_id':cell,'reference':role,'time_weight':sec,'byte_weight':byt,'mean_J_difference':float(d.mean())})
    matrix=np.array(vectors).T
    if matrix.shape!=(80,32):raise ValueError('Locked joint family changed')
    means=matrix.mean(0);se=matrix.std(0,ddof=1)/np.sqrt(80);valid=se>0
    rng=np.random.default_rng(cfg['uncertainty']['seed']);idx=rng.integers(0,80,size=(20000,80))
    resampled=matrix[idx].mean(1);maxstat=np.max(np.abs(resampled[:,valid]-means[valid])/se[valid],axis=1)
    critical=float(np.quantile(maxstat,.95,method='higher'))
    for j,r in enumerate(contrasts):
        for offset,name in [(0,'loss'),(1,'J')]:
            k=2*j+offset;r[name+'_simultaneous_interval']=None if not valid[k] else [float(means[k]-critical*se[k]),float(means[k]+critical*se[k])]
        r['observed_loss_gain']=r['loss_difference']<0;r['observed_cost_gain']=r['J_difference']<0
        r['observed_joint_gain']=r['observed_loss_gain'] and r['observed_cost_gain']
        r['simultaneous_joint_support']=bool(r['loss_simultaneous_interval'] and r['J_simultaneous_interval'] and r['loss_simultaneous_interval'][1]<0 and r['J_simultaneous_interval'][1]<=0)
    summary={'study':STUDY,'configuration_sha256':man['configuration_sha256'],'worlds':80,'comparisons':16,
        'observed_loss_wins':sum(r['observed_loss_gain'] for r in contrasts),
        'observed_cost_wins':sum(r['observed_cost_gain'] for r in contrasts),
        'observed_joint_wins':sum(r['observed_joint_gain'] for r in contrasts),
        'simultaneous_joint_supported':sum(r['simultaneous_joint_support'] for r in contrasts),
        'simultaneous_critical_value':critical,'contrasts':contrasts,'all_outcomes_retained':True,
        'primary_interpretation':'Paired observed mean effects are separate from simultaneous inferential support; an interval crossing zero is inconclusive and does not reverse the observed effect.',
        'all_rows_sha256':sha(p/'all_rows.json')}
    out=ROOT/'reports'/STUDY;out.mkdir(parents=True,exist_ok=True);jwrite(out/'summary.json',summary)
    pd.DataFrame(contrasts).to_csv(out/'all_contrasts.csv',index=False);pd.DataFrame(sensitivity).to_csv(out/'all_price_scenarios.csv',index=False)
    metrics=['cross_entropy','expenditure','complete_process_seconds','complete_elapsed_seconds','complete_logical_bytes','primary_J','accuracy','macro_recall','macro_f1','brier','ece_10_bins']
    table=rows.groupby(['cell_id','selected_role','recipe_id','budget_fraction','multiplier','rounds'],dropna=False)[metrics].agg(['mean','std']);table.columns=['_'.join(t) for t in table.columns];table.reset_index().to_csv(out/'policy_results.csv',index=False)
    lines=['# Independent synthetic confirmation,8 December2026','',
        f"All80 paired independent worlds completed. Observed loss gains: {summary['observed_loss_wins']}/16; observed resource-cost J gains: {summary['observed_cost_wins']}/16; both: {summary['observed_joint_wins']}/16.",
        f"Approximate bootstrap simultaneous95% support for both criteria: {summary['simultaneous_joint_supported']}/16. The joint family has32 coordinates; its fixed bootstrap critical value is {critical:.5f}. There is no finite-sample coverage guarantee.",
        '', '| Cell | Reference | Mean CE difference | Approximate simultaneous95% interval | Mean J difference | Approximate simultaneous95% interval |', '|---|---|---:|---|---:|---|']
    for r in contrasts:lines.append(f"| {r['cell_id']} | {r['reference']} | {r['loss_difference']:.6f} | {r['loss_simultaneous_interval']} | {r['J_difference']:.3f} | {r['J_simultaneous_interval']} |")
    lines+=['','Negative differences favor the selected method. No policy,cap,gamma,checkpoint,price,seed count or interval family changed after independent prediction outcomes. Confidence intervals spanning zero are reported as inconclusive, not as adverse mean effects. Shadow prices are experimental resource conversions, not commercial currency.']
    (out/'CONFIRMATION_REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='contrasts'}));print('\n'.join(lines))
if __name__=='__main__':main()
