"""Post-evaluation diagnostics of immutable OpenRCA2 records; no fitting.

The original selector, phase locks, and primary outcomes never change.
The optional worst-namespace comparator is selected only from saved paid-CV
metrics and is explicitly a new exploratory procedure.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import zipfile
import numpy as np

FRESH = '971e91c944ba46e486983433a50472e73407fcbdaa3fae3f1fa3b1ea2cb09558'
SCORE = 'beebe22d73b5109169ff68254781f864db29f27fd4d1a2df1a5941a031ca9bb6'
SEEDS = (20261801, 20261802, 20261803)
PARENTS = {'hs': [0,0,1,1,2], 'otel-demo':[2,1,1,1,1,2,2], 'ts':[2]*13+[1]*5+[2]*2}
CRITERIA = ('mean_ce', 'worst_namespace_ce', 'namespace_sd')
ROLES = ('reference', 'guarded', 'mcdm')


def sha(p):
    h = hashlib.sha256()
    with aspath(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def aspath(p): return p if hasattr(p, 'open') else Path(p)


def read(p): return json.loads(aspath(p).read_text())


def arrays(p): return np.load(io.BytesIO(aspath(p).read_bytes()))


def write(p, value): Path(p).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def tol(*v): return 64*np.finfo(float).eps*max(1., *(abs(float(x)) for x in v))


def classify(x, *scale):
    return 'gain' if x > tol(x,*scale) else ('loss' if x < -tol(x,*scale) else 'tie')


def authenticate(path, phase, expected=None, arrays=True):
    path=aspath(path)
    if expected is not None: assert sha(path/'COMMITTED.json') == expected
    c=read(path/'COMMITTED.json')
    assert c['fresh_lock_sha256']==FRESH and c['phase']==phase
    derived=read(path/'DERIVED.json') if (path/'DERIVED.json').exists() else None
    if derived:
        assert phase=='paid_cv' and not arrays
        assert derived['original_record_sha256']==c['files']['record.json']
        assert sha(path/'record.json')==derived['derived_record_sha256']
    for f,h in c['files'].items():
        if derived and f=='record.json':continue
        if f!='arrays.npz' or arrays: assert sha(path/f)==h, str(path/f)
    return c


def csvout(p, rows):
    assert rows
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def metrics(Q, y, weights, groups):
    assert np.isfinite(Q).all() and np.max(np.abs(Q.sum(1)-1)) < 1e-12
    losses=-np.log(np.maximum(Q[np.arange(len(y)),y],1e-300))
    gm=np.array([weights[groups==g]@losses[groups==g]/weights[groups==g].sum() for g in sorted(set(groups))])
    return dict(mean_ce=float(weights@losses), worst_namespace_ce=float(gm.max()),
                namespace_sd=float(gm.std(ddof=1)), accuracy=float(weights@(Q.argmax(1)==y)),
                namespace_means=gm.tolist())


def stage(config):
    if config['stage']=='A': return 'A_shared_reference_search'
    return {'transport_scalar':'B_scalar_reference', 'literal_ppi':'B_PPI_reference',
            'transport_axis':'B_directional_increment', 'transport_cross':'B_directional_increment'}[config['family']]


def analyze(branch, out):
    out.mkdir(parents=True,exist_ok=True)
    authenticate(branch/'results/score', 'frozen_TEST_scoring', SCORE)
    truth=arrays(branch/'results/score/arrays.npz')
    roster=read(branch/'results/CV_SELECTION.json')['cv_commit_sha256']
    comparison_rows=[];absolute_rows=[];radius_rows=[];margin_rows=[];resources=[]
    finalists={};counts=Counter();authentication={}
    for key in sorted(roster):
        cvdir=branch/'results/cv'/key
        authenticate(cvdir,'paid_cv',roster[key],arrays=False)
        cv=read(cvdir/'record.json');job=cv['job']
        finaldir=branch/'results/final'/key
        authenticate(finaldir,'locked_final_prediction')
        final=read(finaldir/'record.json')
        authentication[key]={'cv_commit':roster[key], 'final_commit':sha(finaldir/'COMMITTED.json')}
        with arrays(finaldir/'arrays.npz') as z:
            y=truth[job['system']+'_TEST_fine_y']
            if job['task']=='coarse':y=np.array(PARENTS[job['system']])[y]
            measures={role:metrics(z[role+'_Q'],y,z['test_weights'],z['test_groups']) for role in ROLES}
        for role in ROLES:
            absolute_rows.append(dict(**job,selector=role,**{k:measures[role][k] for k in (*CRITERIA,'accuracy')}))
        for reference,candidate in [('reference','guarded'),('reference','mcdm'),('guarded','mcdm')]:
            comparison_rows.append(dict(**job,reference=reference,candidate=candidate,
                **{k+'_gain':measures[reference][k]-measures[candidate][k] for k in CRITERIA}))
        eligible=[r for r in cv['endpoints'] if r['eligible']]
        lookup={r['recipe_key']:r for r in eligible}
        refs=[r for r in eligible if r['config']['stage']=='A' or r['config']['family'] in ('transport_scalar','literal_ppi')]
        ref=cv['selectors']['reference'];ref_alias={tuple(r['alias_signature']) for r in refs}
        unique={}
        for r in sorted(eligible,key=lambda x:x['recipe_key']):
            if r['config']['family'] in ('transport_axis','transport_cross') and tuple(r['alias_signature']) not in ref_alias:
                unique.setdefault(tuple(r['alias_signature']),r)
        admitted=[r for r in unique.values() if ref['metrics']['mean_ce']-r['metrics']['mean_ce']>tol(ref['metrics']['mean_ce'],r['metrics']['mean_ce'])]
        assert len(admitted)==cv['selection_audit']['admitted_count']
        worst=min(admitted,key=lambda r:(r['metrics']['worst_namespace_ce'],r['metrics']['mean_ce'],r['metrics']['namespace_sd'],r['recipe_key'])) if admitted else ref
        finalists[key]={'job':job,'config':worst['config'],'recipe_key':worst['recipe_key'],
            'validation_metrics':worst['metrics'],'fallback':not admitted,'admitted_count':len(admitted),
            'cv_commit_sha256':roster[key], 'scope':'New post-evaluation comparator: strict mean admission then minimum worst-namespace CV CE; no TEST information used in recipe selection.'}
        seen=set();rs=defaultdict(lambda:dict(fits=0,reuses=0,optimizer_evaluations=0,cpu_seconds=0.,optimizer_wall_seconds=0.))
        for r in cv['endpoints']:
            config=r['config'];fid=config.get('fit_id')
            if fid is None or fid in seen:continue
            seen.add(fid)
            value=rs[stage(config)]
            for d in r['fit_diagnostics']:
                if d.get('reused'):value['reuses']+=1
                else:
                    value['fits']+=1
                    value['optimizer_evaluations']+=d['optimization']['evaluations'] or 0
                    value['cpu_seconds']+=d['fit_cost']['cpu_seconds']
                    value['optimizer_wall_seconds']+=d['fit_cost']['wall_seconds']
        assert sum(v['fits'] for v in rs.values())==cv['fit_count']
        assert sum(v['reuses'] for v in rs.values())==cv['reuse_count']
        for st,v in sorted(rs.items()):resources.append(dict(**job,phase='paid_CV',component=st,**v))
        counted=set()
        for role in ROLES:
            selected=final['selectors'][role]
            if selected['recipe_key'] in counted:continue
            counted.add(selected['recipe_key'])
            audit=selected['audit']
            parts={k:audit[k] for k in ('base','teacher','increment','literal_ppi') if k in audit}
            if not parts:parts={'fit':selected['fit']}
            for st,d in parts.items():
                if d.get('reused') or not d.get('fit_cost'):continue
                resources.append(dict(**job,phase='final_refit',component=role+'_'+st,
                    fits=1,reuses=0,optimizer_evaluations=d['optimization']['evaluations'] or 0,
                    cpu_seconds=d['fit_cost']['cpu_seconds'],optimizer_wall_seconds=d['fit_cost']['wall_seconds']))
        counts['sum_job_elapsed_milliseconds']+=1000*cv['elapsed_seconds']
        for selector in ('guarded','mcdm'):
            selected=cv['selectors'][selector]
            cfg=selected['config']
            counts[selector+'_fallback']+=int(selected['recipe_key']==ref['recipe_key'])
            if cfg['family'] not in ('transport_axis','transport_cross'):continue
            counts[selector+'_structured']+=1
            counts[selector+'_radius_maximum']+=int(cfg['radius']==1.)
            comparable=[r for r in eligible if all(r['config'].get(k)==cfg.get(k) for k in (
                'family','base_recipe_key','teacher_recipe_key','direction_id','correction_sign','logit_mode','sign'))]
            assert sorted(r['config']['radius'] for r in comparable)==[.01,.1,1.]
            for row in comparable:
                radius_rows.append(dict(**job,selector=selector,radius=row['config']['radius'],
                    mean_ce=row['metrics']['mean_ce'],worst_namespace_ce=row['metrics']['worst_namespace_ce'],
                    namespace_sd=row['metrics']['namespace_sd'],reference_ce=ref['metrics']['mean_ce'],
                    selected=row['recipe_key']==selected['recipe_key'],
                    max_deterministic_displacement_bound=max(d['effective_correction_norm']/cfg['base_config']['ridge'] for d in row['fit_diagnostics'])))
            nonalias=[r for r in admitted if tuple(r['alias_signature'])!=tuple(selected['alias_signature'])]
            runner=min((r['metrics']['mean_ce'] for r in nonalias),default=float('nan'))
            scalar=[r for r in refs if r['config']['family']=='transport_scalar' and
                all(r['config'].get(k)==cfg.get(k) for k in ('base_recipe_key','teacher_recipe_key','logit_mode','sign'))]
            scalar_best=min(r['metrics']['mean_ce'] for r in scalar)
            margin_rows.append(dict(**job,selector=selector,selected_cv_ce=selected['metrics']['mean_ce'],
                reference_cv_ce=ref['metrics']['mean_ce'],admission_margin=ref['metrics']['mean_ce']-selected['metrics']['mean_ce'],
                runner_up_mean_ce=runner,runner_up_mean_margin=runner-selected['metrics']['mean_ce'],
                same_teacher_scalar_best_ce=scalar_best,same_teacher_scalar_margin=scalar_best-selected['metrics']['mean_ce'],
                admitted_alternatives=len(admitted),cv_namespaces=len(cv['folds'])))
    truth.close()
    totals=defaultdict(lambda:dict(fits=0,reuses=0,optimizer_evaluations=0,cpu_seconds=0.,optimizer_wall_seconds=0.))
    for r in resources:
        name=r['phase']+'/'+r['component']
        for k in totals[name]:totals[name][k]+=r[k]
    original_audit=read(branch/'SAVED_FRESH_RUNNER_AUDIT.json')['actual_costs']
    cv_cpu=sum(v['cpu_seconds'] for k,v in totals.items() if k.startswith('paid_CV/'))
    cv_wall=sum(v['optimizer_wall_seconds'] for k,v in totals.items() if k.startswith('paid_CV/'))
    assert abs(cv_cpu-original_audit['fit_cpu_seconds'])<1e-7
    grouped=defaultdict(list)
    for row in absolute_rows:grouped[(row['system'],row['view'],row['task'],row['selector'])].append(row)
    panels=[]
    for (system,view,task,selector),items in sorted(grouped.items()):
        assert sorted(r['seed'] for r in items)==list(SEEDS)
        panels.append(dict(system=system,view=view,task=task,selector=selector,
            **{k:float(np.mean([r[k] for r in items])) for k in (*CRITERIA,'accuracy')}))
    panel_lookup={(r['system'],r['view'],r['task'],r['selector']):r for r in panels}
    comparisons=[]
    for system,view,task in sorted({k[:3] for k in panel_lookup}):
        for reference,candidate in [('reference','guarded'),('reference','mcdm'),('guarded','mcdm')]:
            a=panel_lookup[(system,view,task,reference)];b=panel_lookup[(system,view,task,candidate)]
            comparisons.append(dict(system=system,view=view,task=task,reference=reference,candidate=candidate,
                **{k+'_gain':a[k]-b[k] for k in CRITERIA},
                **{k+'_classification':classify(a[k]-b[k],a[k],b[k]) for k in CRITERIA}))
    summary={f'{a}_to_{b}':{k:dict(Counter(r[k+'_classification'] for r in comparisons if r['reference']==a and r['candidate']==b)) for k in CRITERIA}
             for a,b in [('reference','guarded'),('reference','mcdm'),('guarded','mcdm')]}
    csvout(out/'MCDM_HELDOUT_CRITERIA_PER_SEED.csv',absolute_rows)
    csvout(out/'MCDM_HELDOUT_CRITERIA_PANELS.csv',panels)
    csvout(out/'MCDM_HELDOUT_CRITERIA_PAIRED.csv',comparisons)
    csvout(out/'RADIUS_VALIDATION_CURVES.csv',radius_rows)
    csvout(out/'SELECTION_MARGINS.csv',margin_rows)
    csvout(out/'MEASURED_SELECTOR_RESOURCES.csv',resources)
    write(out/'MIN_WORST_SELECTIONS.json', {'schema':'exploratory-admitted-min-worst-v1','jobs':finalists,
        'rule':'Same strict-mean-CE admission and alias collapse as frozen study; lexicographic minimum (worst_namespace_ce, mean_ce, namespace_sd, recipe_key). Exact reference fallback if empty.',
        'selection_data':'Previously frozen paid TRAIN CV only; procedure defined after original TEST scoring.',
        'source_sha256':sha(__file__),'fresh_lock_sha256':FRESH,'cv_selection_sha256':sha(branch/'results/CV_SELECTION.json')})
    info={'scope':'Secondary diagnostics; frozen predictions and original selectors unchanged. Namespace criteria calculated per acquisition and averaged over the three seeds, not over pooled ensembles.',
        'counts':dict(counts),'mcdm_criterion_counts':summary,'resources':dict(totals),
        'cv_elapsed_sum_seconds':counts['sum_job_elapsed_milliseconds']/1000,
        'cv_optimizer_wall_sum_seconds':cv_wall,
        'cv_other_wall_sum_seconds':counts['sum_job_elapsed_milliseconds']/1000-cv_wall,
        'runtime_scope':'Recorded solver CPU and summed per-job elapsed time; not concurrent launch latency. Overhead is pooled, not attributed to individual families. Final fits deduplicated by selected recipe. No measured network deployment.',
        'authentication':authentication,'analysis_source_sha256':sha(__file__),
        'python':platform.python_version(),'numpy':np.__version__}
    write(out/'SAVED_DIAGNOSTICS.json',info)
    lines=['# Saved OpenRCA2 diagnostics','',info['scope'],'',
        'All maxima and sample standard deviations are taken across TEST namespaces within each acquisition seed, then the three values are averaged. These are descriptive preference outcomes, with no new significance claim.','',
        '## Held-out criterion changes','', '| Comparison | Mean CE gain / tie / loss | Worst-namespace CE | Namespace SD |','|---|---:|---:|---:|']
    for name,values in summary.items():
        fields=[' / '.join(str(values[k].get(c,0)) for c in ('gain','tie','loss')) for k in CRITERIA]
        lines.append('| '+name.replace('_to_',' to ')+' | '+' | '.join(fields)+' |')
    lines+=['','## Recorded computation','', '| Phase / component | Fits | CPU seconds | Sum optimizer wall seconds |','|---|---:|---:|---:|']
    for name,v in sorted(totals.items()):lines.append(f"| {name} | {v['fits']} | {v['cpu_seconds']:.6f} | {v['optimizer_wall_seconds']:.6f} |")
    lines+=['',f"CV total job wall sum: {info['cv_elapsed_sum_seconds']:.6f} seconds. Non-solver remainder: {info['cv_other_wall_sum_seconds']:.6f} seconds.",
        '',info['runtime_scope'], '',
        'Stage A supplies the anchor and donor teacher choices shared by all selectors. The scalar and PPI rows complete the declared reference menu. Directional fitting is the incremental cost of both structured selectors; TOPSIS and minimum CE share those same fits. A standalone pipeline pays the full common label bank, while research execution shares banks across tasks. None of these counts is converted into a monetary price.','',
        '## Radius and selection diagnostics','',
        f"Guarded structured selections: {counts['guarded_structured']}; maximum-radius selections: {counts['guarded_radius_maximum']}; exact reference fallbacks: {counts['guarded_fallback']}.",
        'The curves vary radius only, keeping the chosen base, teacher, direction, sign and output transform fixed. The exported deterministic displacement bound is increment norm divided by ridge; it is not the observed coefficient displacement or a selected-model prediction guarantee. Actual final coefficient displacements are evaluated separately.','',
        'The new minimum-worst-namespace comparator is explicitly post-evaluation. Its config selection reads only the saved TRAIN CV values. It cannot turn the already exposed TEST sample into fresh confirmation.']
    (out/'SAVED_DIAGNOSTICS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'criterion_counts':summary,'cv_cpu_seconds':cv_cpu,'cv_other_wall_seconds':info['cv_other_wall_sum_seconds'],'worst_configs':len(finalists),'counts':dict(counts)},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--branch',type=Path)
    source.add_argument('--archive',type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    if args.archive:
        with zipfile.ZipFile(args.archive) as z:
            analyze(zipfile.Path(z,'original_openrca2/'),args.output)
    else:
        analyze(args.branch,args.output)
