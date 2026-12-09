#!/usr/bin/env python3
"""Portable development, prospective freeze, confirmation and analysis entry point."""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from certified_core import (POLICIES, CorrectionCache, PaidEvidenceStore,
                            array_hash, execute_policy, make_world)


def defaults():
    return {
        'study': 'prospective_certified_cost_to_radius_20261208',
        'development_seeds': [7101, 7102, 7103, 7104],
        'confirmation_seeds': list(range(920260901, 920260933)),
        'n_clients': 8, 'n_train_per_client': 1024, 'total_target_cases': 8192,
        'dimension': 32, 'fine_classes': 12, 'coarse_classes': 4,
        'feature_sigma': .12,
        'tasks': ['coarse', 'fine'], 'radii': [.05, .10, .20],
        'radius_origin': 'Existing manuscript retained-certificate diagnostic grid; chosen before this study outcomes',
        'cumulative_cap_fractions': [.25, .50],
        'whole_run_delta': .05, 'channel_delta': .01,
        'moment_delta_per_epoch': .02, 'gold_delta_per_epoch': .025,
        'epochs': 2, 'production_looks_per_epoch_max': 1,
        'family_rates': [.10, .55],
        'fine_profiles': [[.10,.08,.03], [.55,.20,.08]],
        'policies': list(POLICIES),
        'audit_cap_per_client_epoch': 64, 'audit_share': .20,
        'covariance_pilot_per_client': 16,
        'covariance_shrinkage': .10, 'covariance_iterations': 5,
        'covariance_power_clip': [-2.,2.],
        'comparison_scope': 'Fixed-target cost to a requested moment radius; no test prediction outcome',
        'target': 'sum_i p_i/N_i sum_j C e_yij x_ij^T, p_i=1/8',
        'terminal_restriction': 'Channel and covariance heuristics use equal variance allowance across clients; minimum-cost single-source decoder plan or fixed-power multi-proxy rectifier allocation. Pure gold uses rounded continuous global cost allocation with heterogeneous finite caps, not exact integer optimization.',
        'retention_disabled_scope': 'Discard old weak moment/certificate only; preserve all paid gold and any gold-only certificate',
        'drift': 'Scheduled switch of profile and within-family permutation; features, labels, pools, ontology and p unchanged',
        'infeasibility': 'No production is bought if its frozen plan exceeds the remaining cumulative cap; audit costs remain charged',
        'selection': 'No confirmation tuning, interim selection, favorable-world filtering or radius-grid change',
        'uncertainty': 'Whole-world paired bootstrap, 4000 draws, pointwise descriptive 95% intervals; no independent-panel or exact finite-sample bootstrap guarantee',
        'max_workers': 2, 'blas_threads': 1,
    }


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode() + b'\n')
    temp.replace(path)


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*.py')) if '__pycache__' not in str(p)}


def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'libraries': {n: importlib.metadata.version(n) for n in ('numpy','scipy','threadpoolctl')},
            'max_workers': 2, 'blas_threads': 1}


def run_world(payload):
    seed, cfg, output = payload
    output = Path(output)
    threadpool_limits(limits=1)
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    X, p, menu, labels, truths, metadata = make_world(seed, cfg)
    # Evaluation-only target and truth are unavailable to execute_policy arguments.
    targets = {'coarse': menu.coarse, 'fine': np.eye(menu.K)}
    moments = {task: sum(p[i]/len(X[i]) * C[:,labels[i]] @ X[i]
                        for i in range(len(X))) for task,C in targets.items()}
    caches = {task: CorrectionCache(menu,C) for task,C in targets.items()}
    metadata['target_hashes'] = {task: array_hash(m) for task,m in moments.items()}
    setup_seconds = time.process_time() - start_cpu
    jobs = [(task, radius, policy) for task in cfg['tasks']
            for radius in cfg['radii'] for policy in cfg['policies']]
    order = np.random.default_rng(np.random.SeedSequence([seed,640231])).permutation(len(jobs))
    rows = []
    path = output / 'worlds' / f'world_{seed}.jsonl.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with gzip.open(temp, 'wt', encoding='utf-8', compresslevel=6) as stream:
        stream.write(json.dumps({'kind':'world_metadata','seed':seed,**metadata})+'\n')
        for job in order:
            task, epsilon, policy = jobs[job]
            C = targets[task]
            store = PaidEvidenceStore(menu, X, labels, truths[0], seed=seed)
            previous = None
            runseed = int(seed + round(epsilon*10000) + (0 if task=='coarse' else 100000))
            for epoch in range(2):
                if epoch:
                    store.advance_epoch(truths[epoch], epoch=epoch)
                result = execute_policy(store,p,C,caches[task],policy,epsilon,cfg,runseed,previous)
                error = (float(np.linalg.norm(np.asarray(result['moment'])-moments[task]))
                         if result['success'] else None)
                # Only here, after the decision/production block, is truth inspected.
                kept = (all(int(truths[epoch][i]) in sup for i,ss in enumerate(result['supports'])
                            for sup in ss) if result['supports'] else None)
                result.update(seed=seed,task=task,epsilon=epsilon,policy=policy,epoch=epoch,
                              actual_error=error,
                              error_within_radius=None if error is None else bool(error<=result['radius']+1e-10),
                              channel_true_hypotheses_retained=kept,
                              census_tariff=metadata['gold_census_tariff'],
                              target_hash=metadata['target_hashes'][task],
                              fixed_feature_hash=metadata['feature_hash'])
                stream.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
                row = {k:v for k,v in result.items() if k not in (
                    'moment','local_plans','audits','supports','streams','diagnostics','ledger')}
                row['audit_count'] = len(result['audits'])
                row['production_sources'] = [r['source'] for r in result['local_plans']]
                row['any_rectifier'] = any(r['kind']=='rectifier' for r in result['local_plans'])
                rows.append(row)
                if result['success']:
                    previous = result
    temp.replace(path)
    info = {'seed':seed,'rows':len(rows),'setup_cpu_seconds':setup_seconds,
            'complete_cpu_seconds':time.process_time()-start_cpu,
            'complete_wall_seconds':time.perf_counter()-start_wall,
            'world_record_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'world_record_bytes':path.stat().st_size}
    write_json(output/'worlds'/f'summary_{seed}.json', {'info':info,'rows':rows})
    print(json.dumps({'completed_world':seed,'rows':len(rows),
                      'cpu_seconds':round(info['complete_cpu_seconds'],3)}),flush=True)
    return info


def summarize(output, cfg, input_dir=None):
    source=Path(input_dir) if input_dir is not None else output
    groups = [json.loads(p.read_text()) for p in sorted((source/'worlds').glob('summary_*.json'))]
    if groups:
        rows = [r for g in groups for r in g['rows']]
        compute_records=[g['info'] for g in groups]
    else:
        rows=json.loads((source/'all_rows.json').read_text())
        metadata=source/'world_compute_records.json'
        compute_records=json.loads(metadata.read_text()) if metadata.exists() else []
    seeds = sorted({r['seed'] for r in rows})
    rng = np.random.default_rng(640233)
    boot = rng.integers(0,len(seeds),size=(4000,len(seeds)))
    tables=[]
    for task in cfg['tasks']:
        for eps in cfg['radii']:
            for epoch in range(2):
                for policy in cfg['policies']:
                    use=sorted([r for r in rows if r['task']==task and r['epsilon']==eps
                                and r['epoch']==epoch and r['policy']==policy],key=lambda r:r['seed'])
                    if len(use)!=len(seeds):
                        raise ValueError('Incomplete policy/world cell')
                    success=np.array([r['success'] for r in use],bool)
                    cost=np.array([r['total_cost']/r['census_tariff'] for r in use])
                    cpu=np.array([r['cpu_seconds'] for r in use])
                    finite_errors=[r['actual_error'] for r in use if r['success']]
                    item={'task':task,'epsilon':eps,'epoch':epoch,'policy':policy,
                          'worlds':len(use),'successes':int(success.sum()),
                          'failures':int((~success).sum()),
                          'mean_actual_cost_fraction':float(cost.mean()),
                          'mean_successful_cost_fraction':float(cost[success].mean()) if success.any() else None,
                          'mean_cpu_seconds':float(cpu.mean()),
                          'mean_actual_cost_pointwise95':np.quantile(cost[boot].mean(1),[.025,.975]).tolist(),
                          'mean_cpu_pointwise95':np.quantile(cpu[boot].mean(1),[.025,.975]).tolist(),
                          'retained_estimates':sum(r['action']=='retain' for r in use),
                          'certificate_misses':sum(r['error_within_radius'] is False for r in use),
                          'channel_exclusion_worlds':sum(r['channel_true_hypotheses_retained'] is False for r in use),
                          'mean_realized_error_successful':float(np.mean(finite_errors)) if finite_errors else None,
                          'mean_audits':float(np.mean([r['audit_count'] for r in use])),
                          'planned_rectifier_selections':sum(r['any_rectifier'] for r in use),
                          'executed_rectifier_productions':sum(r['any_rectifier'] and r['success']
                                                              and r['action']=='fresh_production' for r in use),
                          'mean_logical_payload_bytes':float(np.mean([r['logical_payload_bytes'] for r in use]))}
                    tables.append(item)
    paired=[]
    for task in cfg['tasks']:
        for eps in cfg['radii']:
            for epoch in range(2):
                lookup={(r['policy'],r['seed']):r for r in rows if
                        r['task']==task and r['epsilon']==eps and r['epoch']==epoch}
                for reference in cfg['policies']:
                    if reference=='shared': continue
                    a=[lookup['shared',s] for s in seeds]; b=[lookup[reference,s] for s in seeds]
                    joint=np.array([x['success'] and y['success'] for x,y in zip(a,b)])
                    d=np.array([(y['total_cost']-x['total_cost'])/x['census_tariff'] for x,y in zip(a,b)])
                    sd=np.array([int(x['success'])-int(y['success']) for x,y in zip(a,b)])
                    item={'task':task,'epsilon':eps,'epoch':epoch,'reference':reference,
                          'shared_minus_reference_success_rate':float(sd.mean()),
                          'success_rate_difference_pointwise95':np.quantile(sd[boot].mean(1),[.025,.975]).tolist(),
                          'jointly_successful_worlds':int(joint.sum()),
                          'reference_minus_shared_cost_fraction_all_worlds':float(d.mean()),
                          'cost_comparison_all_worlds_is_not_a_saving_when_success_differs':True,
                          'cost_difference_all_worlds_pointwise95':np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
                          'reference_minus_shared_cost_fraction_joint_success':float(d[joint].mean()) if joint.any() else None}
                    if joint.any():
                        js=d[joint]
                        idx=rng.integers(0,len(js),size=(4000,len(js)))
                        item['joint_success_cost_difference_pointwise95']=np.quantile(js[idx].mean(1),[.025,.975]).tolist()
                    paired.append(item)
    overall=[]
    for task in cfg['tasks']:
        for eps in cfg['radii']:
            for policy in cfg['policies']:
                use=[r for r in rows if r['task']==task and r['epsilon']==eps and r['policy']==policy]
                misses={r['seed'] for r in use if r['error_within_radius'] is False}
                overall.append({'task':task,'epsilon':eps,'policy':policy,'worlds':len(seeds),
                                'worlds_with_any_certificate_miss':len(misses),
                                'unconditional_event_failure_denominator':len(seeds),
                                'declared_upper_failure_probability':cfg['whole_run_delta']})
    result={'complete_worlds':len(seeds),'seeds':seeds,'rows':len(rows),
            'cells':tables,'paired_comparisons':paired,'whole_run_coverage':overall,
            'compute_records':compute_records,
            'scope':'All planned cells retained. Bootstrap intervals are descriptive, pointwise, and resample whole worlds.'}
    write_json(output/'summary.json',result)
    write_json(output/'all_rows.json',rows)
    write_json(output/'world_compute_records.json',compute_records)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--input',type=Path,help='Saved input directory for analysis; no world generation')
    parser.add_argument('--mode',choices=['development','freeze','confirmation','analyze'],required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--dev-worlds',type=int,default=4)
    args=parser.parse_args()
    root,output=args.root.resolve(),args.output.resolve()
    if root != Path(__file__).resolve().parent or not 1<=args.workers<=2:
        raise ValueError('Use this source root and at most two workers')
    output.mkdir(parents=True,exist_ok=True)
    freeze=root/'protocol_frozen.json'
    if args.mode=='freeze':
        if freeze.exists(): raise ValueError('Prospective freeze already exists; preserve it')
        cfg=defaults()
        cfg.update(frozen=True,frozen_utc=datetime.now(timezone.utc).isoformat(),
                   source_sha256=hashes(root),environment=environment(),
                   supporting_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest()
                       for n in ['PROTOCOL_AND_CERTIFICATES.md','FINAL_CHECKS.json','finite_policy_comparison.json']})
        write_json(freeze,cfg)
        print(freeze)
        return
    if args.mode=='confirmation':
        cfg=json.loads(freeze.read_text())
        if cfg['source_sha256']!=hashes(root) or cfg['confirmation_seeds']!=list(range(920260901,920260933)):
            raise ValueError('Frozen sources or confirmation namespace changed')
        authorization=root/'CONFIRMATION_AUTHORIZATION.json'
        auth=json.loads(authorization.read_text())
        if not auth.get('authorized') or auth.get('protocol_sha256')!=hashlib.sha256(freeze.read_bytes()).hexdigest():
            raise ValueError('Root review authorization must identify this exact prospective lock')
        cfg['authorization_sha256']=hashlib.sha256(authorization.read_bytes()).hexdigest()
        seeds=cfg['confirmation_seeds']
    elif args.mode=='development':
        if freeze.exists(): raise ValueError('No development after prospective freeze')
        cfg=defaults()
        seeds=cfg['development_seeds'][:args.dev_worlds]
    else:
        source=args.input.resolve() if args.input is not None else output
        cfg=json.loads((source/'config.json').read_text())
        write_json(output/'config.json',cfg)
        print(json.dumps({'summary_rows':summarize(output,cfg,source)['rows']}))
        return
    cfg['execution_mode']=args.mode
    cfg['executed_seeds']=seeds
    cfg['entry_source_sha256']=hashes(root)
    write_json(output/'config.json',cfg)
    if list((output/'worlds').glob('world_*.jsonl.gz')):
        raise ValueError('Refuse to overwrite prior world outcomes; use a new output directory')
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        infos=list(pool.map(run_world,[(s,cfg,str(output)) for s in seeds]))
    if len(infos)!=len(seeds): raise ValueError('Incomplete run')
    result=summarize(output,cfg)
    write_json(output/'manifest.json',{'complete':True,'mode':args.mode,'worlds':len(seeds),
        'rows':result['rows'],'source_sha256':hashes(root),
        'config_sha256':hashlib.sha256((output/'config.json').read_bytes()).hexdigest(),
        'driver_wall_seconds':time.perf_counter()-started,'sum_world_cpu_seconds':sum(v['complete_cpu_seconds'] for v in infos),
        'environment':environment(),'all_prespecified_worlds_retained':True})
    print(json.dumps({'complete':True,'mode':args.mode,'worlds':len(seeds),'rows':result['rows']}),flush=True)


if __name__=='__main__':
    main()
