"""Complete development selection; no confirmatory interpretation of intervals."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run_historical_recycling_20261208 import ROOT,STUDY,sha,jwrite

def main():
 p=ROOT/'results'/STUDY;manifest=json.loads((p/'manifest.json').read_text())
 if not manifest['complete']:raise ValueError('Complete locked grid required')
 rows=pd.DataFrame(json.loads((p/'all_rows.json').read_text()))
 keys=['cell_id','feature_sigma','ontology','reference_budget_fraction','budget_fraction','candidate','family','setting_id','rounds']
 metrics=['cross_entropy','accuracy','macro_recall','macro_f1','brier','ece_10_bins','expenditure','complete_process_seconds','complete_elapsed_seconds','complete_logical_bytes','primary_J']
 grouped=rows.groupby(keys,dropna=False)[metrics].agg(['mean','std']).reset_index()
 grouped.columns=['_'.join(x).rstrip('_') if isinstance(x,tuple) else x for x in grouped.columns]
 selected=[]
 for cell,g in grouped.groupby('cell_id'):
  for family,part in [('candidate',g[g.candidate]),('empirical_gold',g[g.family=='empirical_gold']),('matched_PPSSL',g[g.family=='matched_PPSSL'])]:
   r=part.sort_values(['cross_entropy_mean','complete_process_seconds_mean','rounds','setting_id']).iloc[0].to_dict();r['selected_family']=family;selected.append(r)
 out=ROOT/'reports'/STUDY;out.mkdir(parents=True,exist_ok=True)
 grouped.to_csv(out/'configuration_summary.csv',index=False)
 pd.DataFrame(selected).to_csv(out/'selected_settings.csv',index=False)
 contrasts=[];sensitivity=[]
 for cell in sorted(rows.cell_id.unique()):
  sel=[r for r in selected if r['cell_id']==cell];c=next(r for r in sel if r['selected_family']=='candidate')
  a=rows[(rows.setting_id==c['setting_id'])&(rows['rounds']==c['rounds'])].set_index('seed').sort_index()
  for b in [r for r in sel if r['selected_family']!='candidate']:
   z=rows[(rows.setting_id==b['setting_id'])&(rows['rounds']==b['rounds'])].set_index('seed').sort_index()
   if not a.index.equals(z.index) or len(a)!=8:raise ValueError('Unpaired grid')
   r={'cell_id':cell,'reference':b['selected_family'],'candidate':c['setting_id'],'candidate_rounds':int(c['rounds']),'reference_rounds':int(b['rounds']),
      'candidate_CE':float(a.cross_entropy.mean()),'reference_CE':float(z.cross_entropy.mean()),
      'candidate_J':float(a.primary_J.mean()),'reference_J':float(z.primary_J.mean())}
   for name in metrics:
    d=(a[name]-z[name]).to_numpy();mean=float(d.mean());hw=float(student.ppf(.975,7)*d.std(ddof=1)/np.sqrt(8))
    r[name+'_difference']=mean;r[name+'_descriptive_interval']=[mean-hw,mean+hw]
    r[name+'_paired_differences']=d.tolist()
   r['both_mean_improve']=r['cross_entropy_difference']<0 and r['primary_J_difference']<0
   contrasts.append(r)
   for sec in [0.,1.,10.,100.,1000.]:
    for byt in [0.,1e-6,1e-4]:
     delta=(a.expenditure-z.expenditure)+sec*(a.complete_process_seconds-z.complete_process_seconds)+byt*(a.complete_logical_bytes-z.complete_logical_bytes)
     sensitivity.append({'cell_id':cell,'reference':b['selected_family'],'time_weight':sec,'byte_weight':byt,'mean_J_difference':float(delta.mean())})
 summary={'study':STUDY,'configuration_sha256':manifest['configuration_sha256'],'worlds':8,
    'selected_development_only':True,'loss_mean_wins':sum(r['cross_entropy_difference']<0 for r in contrasts),
    'J_mean_wins':sum(r['primary_J_difference']<0 for r in contrasts),'joint_mean_wins':sum(r['both_mean_improve'] for r in contrasts),
    'total_primary_comparisons':16,'contrasts':contrasts,'selected':selected,
    'interval_scope':'Pointwise paired t intervals descriptive only; ignore development selection and do not establish a confirmatory claim',
    'reserved_outcomes_accessed':False,'source_rows_sha256':sha(p/'all_rows.json')}
 jwrite(out/'summary.json',summary);pd.DataFrame(sensitivity).to_csv(out/'all_price_scenarios.csv',index=False)
 lines=['# Bias-qualified pilot recycling development, 8 December 2026','',
    f"All {manifest['banks']} banks, {manifest['trajectories']} trajectories and {manifest['checkpoint_rows']} checkpoints completed.",
    f"Selected mean-loss gains: {summary['loss_mean_wins']}/16; selected mean J gains: {summary['J_mean_wins']}/16; both: {summary['joint_mean_wins']}/16.",
    '', 'These are development-selected results, not an independent test. Gamma shrinks the original unconditional fixed-model correction bias but has no guaranteed variance or trained-iterate improvement.',
    '', '| Cell | Candidate | Updates | CE | Gold CE | PP-SSL CE | Candidate J |', '|---|---|---:|---:|---:|---:|---:|']
 for cell in sorted(rows.cell_id.unique()):
  ss=[r for r in selected if r['cell_id']==cell];c=next(r for r in ss if r['selected_family']=='candidate');g=next(r for r in ss if r['selected_family']=='empirical_gold');pp=next(r for r in ss if r['selected_family']=='matched_PPSSL')
  lines.append(f"| {cell} | {c['setting_id']} | {int(c['rounds'])} | {c['cross_entropy_mean']:.6f} | {g['cross_entropy_mean']:.6f} | {pp['cross_entropy_mean']:.6f} | {c['primary_J_mean']:.3f} |")
 lines+=['','All signed paired differences, intervals, acquisition receipts, source hashes, predictions, and the original 15 resource scenarios remain in the accompanying records. No completed confirmation outcome was modified or newly accessed.']
 (out/'DEVELOPMENT_REPORT.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps({k:v for k,v in summary.items() if k not in ['contrasts','selected']}));print('\n'.join(lines))
if __name__=='__main__':main()
