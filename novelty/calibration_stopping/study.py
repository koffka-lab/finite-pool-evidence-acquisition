#!/usr/bin/env python3
"""Development, prospective freeze, confirmation and saved-result analysis.

Confirmation requires a separately written root-agent authorization referring
to the completed frozen protocol.  No confirmation world is made by freeze.
"""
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
from scipy.stats import beta, binomtest
from threadpoolctl import threadpool_limits

from fixed_budget import ROOT, core, execute_adaptive, execute_fixed
from run_certified_study import defaults

HERE = Path(__file__).resolve().parent


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def config():
    c = defaults()
    c.update({
        'study': 'matched_calibration_stopping_20261208',
        'development_seeds': list(range(731208101, 731208113)),
        'confirmation_seeds': list(range(731208201, 731208265)),
        'fixed_audit_budgets': [0, 4, 8, 16, 24, 32, 48, 64],
        'first_epoch_only': True,
        'failure_funding': 'Preserve original two-epoch funding and execute only epoch zero; no favorable reallocation of failure allowance',
        'policies': ['adaptive', 'development_selected_fixed'],
        'fixed_action_ranking': 'Unchanged core.choose_audit, all four sources, common task-equivalence grouping, same RNG convention',
        'fixed_stopping': 'Count budget; same common audit tariff cap; stop if no affordable action has information above original tolerance. Omit only the adaptive optimistic-terminal-cost stop tests.',
        'development_selection': 'Separate selection in each of six task/radius cells: maximize successful certifications; minimize mean cap-penalized selection score; minimize mean actual tariff; choose smaller budget.',
        'selection_score': 'Actual tariff/census for a success; 0.25 for a failure. This is a development selection loss, not actual expenditure.',
        'confirmation_outcomes': ['paired certification outcomes', 'actual acquisition tariff including failed requests', 'conditional tariff contrast among jointly successful worlds', 'paid calibration counts and tariff', 'CPU and wall seconds', 'logical payload bytes', 'returned-certificate errors'],
        'primary_mechanism_regime': 'Radius 0.10, chosen from the previously exposed regime; both other existing radii retained without filtering.',
        'uncertainty': '20000 paired whole-world bootstrap replicates. Approximate simultaneous 95% max-standardized intervals across all estimable six conditional joint-success cost contrasts; all-world actual-cost intervals form a separately labeled six-cell family. Pointwise exact binomial return-rate and discordance intervals; no degenerate bootstrap claim of certainty.',
        'bootstrap_replicates': 20000, 'bootstrap_seed': 731208991,
        'selection': 'No confirmation generation before freeze and root execution authorization; no confirmation tuning or cell filtering; all selected settings and all six comparisons frozen.',
        'counterfactual_scope': 'Same legal terminal plan family and information contract; compare calibration stopping only, not a full MultiPPI or globally optimal policy.',
    })
    return c


def key(task, epsilon):
    return f'{task}:{epsilon:.2f}'


def source_hashes():
    paths = [HERE / 'study.py', HERE / 'fixed_budget.py',
             ROOT / 'certified/certified_core.py', ROOT / 'certified/run_certified_study.py']
    paths += sorted((ROOT / 'certified/vendor').glob('*.py'))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def environment():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'libraries': {n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'threadpoolctl')},
            'max_workers': 2, 'blas_threads': 1}


def scientific_record(result):
    r = {k: v for k, v in result.items() if k not in ('cpu_seconds', 'wall_seconds')}
    r['ledger'] = [{k: v for k, v in entry.items() if k not in ('cpu_seconds', 'wall_seconds')}
                   for entry in result['ledger']]
    return r


def run_world(payload):
    seed, cfg, stage, selected, outdir, expected_hashes = payload
    outdir = Path(outdir)
    if source_hashes() != expected_hashes:
        raise ValueError('Source closure changed before a world started')
    threadpool_limits(limits=1)
    cpu, wall = time.process_time(), time.perf_counter()
    X, p, menu, labels, truths, metadata = core.make_world(seed, cfg)
    targets = {'coarse': menu.coarse, 'fine': np.eye(menu.K)}
    moments = {task: sum(p[i] / len(X[i]) * C[:, labels[i]] @ X[i]
                        for i in range(len(X))) for task, C in targets.items()}
    caches = {task: core.CorrectionCache(menu, C) for task, C in targets.items()}
    metadata['target_hashes'] = {task: core.array_hash(m) for task, m in moments.items()}
    setup_cpu = time.process_time() - cpu
    jobs = []
    for task in cfg['tasks']:
        for eps in cfg['radii']:
            jobs.append((task, eps, 'adaptive', None))
            budgets = cfg['fixed_audit_budgets'] if stage == 'development' else [selected[key(task, eps)]]
            jobs += [(task, eps, 'fixed', b) for b in budgets]
    order = np.random.default_rng(np.random.SeedSequence([seed, 731208993])).permutation(len(jobs))
    path = outdir / 'worlds' / f'world_{seed}.jsonl.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or (outdir / 'worlds' / f'summary_{seed}.json').exists():
        raise ValueError('Refusing to overwrite a completed world')
    temp = path.with_suffix('.tmp')
    rows = []
    with gzip.open(temp, 'wt', encoding='utf-8', compresslevel=6) as stream:
        stream.write(json.dumps({'kind': 'world_metadata', 'seed': seed, 'stage': stage,
                                  'config_sha256': digest(cfg), **metadata}) + '\n')
        for ix in order:
            task, eps, arm, budget = jobs[int(ix)]
            store = core.PaidEvidenceStore(menu, X, labels, truths[0], seed=seed)
            runseed = int(seed + round(eps * 10000) + (0 if task == 'coarse' else 100000))
            if arm == 'adaptive':
                result = execute_adaptive(store, p, targets[task], caches[task], eps, cfg, runseed)
            else:
                result = execute_fixed(store, p, targets[task], caches[task], eps, cfg, runseed, budget)
            # Only evaluation after acquisition may inspect target or latent channel.
            actual_error = (float(np.linalg.norm(np.asarray(result['moment']) - moments[task]))
                            if result['success'] else None)
            kept = all(int(truths[0][i]) in sup for i, ss in enumerate(result['supports']) for sup in ss)
            result.update(seed=seed, stage=stage, task=task, epsilon=eps, arm=arm,
                          fixed_audit_budget=budget, epoch=0, actual_error=actual_error,
                          error_within_radius=None if actual_error is None else bool(actual_error <= result['radius'] + 1e-10),
                          channel_true_hypotheses_retained=bool(kept),
                          census_tariff=metadata['gold_census_tariff'], target_hash=metadata['target_hashes'][task],
                          fixed_feature_hash=metadata['feature_hash'])
            record = scientific_record(result)
            record_sha = digest(record)
            stream.write(json.dumps({'kind': 'paid_policy_record', 'scientific_sha256': record_sha,
                                      'result': record}, separators=(',', ':'), allow_nan=False) + '\n')
            row = {k: v for k, v in result.items() if k not in
                   ('moment', 'local_plans', 'audits', 'supports', 'streams', 'diagnostics', 'ledger')}
            row.update(audit_count=len(result['audits']),
                       audit_tariff=float(sum(a['price'] for a in result['audits'])),
                       audit_counts_by_client=[sum(a['client'] == i for a in result['audits']) for i in range(menu.n_clients)],
                       production_sources=[a['source'] for a in result['local_plans']],
                       scientific_record_sha256=record_sha,
                       selection_score=(result['total_cost'] / metadata['gold_census_tariff']
                                        if result['success'] else cfg['cumulative_cap_fractions'][0]))
            rows.append(row)
    temp.replace(path)
    info = {'seed': seed, 'stage': stage, 'rows': len(rows), 'config_sha256': digest(cfg),
            'source_hashes_sha256': digest(expected_hashes),
            'setup_cpu_seconds': setup_cpu, 'complete_cpu_seconds': time.process_time() - cpu,
            'complete_wall_seconds': time.perf_counter() - wall,
            'world_record_sha256': file_hash(path), 'world_record_bytes': path.stat().st_size,
            'completed_utc': utc()}
    write_json(outdir / 'worlds' / f'summary_{seed}.json', {'info': info, 'rows': rows})
    print(json.dumps({'completed_world': seed, 'stage': stage, 'rows': len(rows),
                      'cpu_seconds': round(info['complete_cpu_seconds'], 3),
                      'record_bytes': info['world_record_bytes']}), flush=True)
    return info


def read_rows(outdir, expected_seeds=None):
    groups = [json.loads(p.read_text()) for p in sorted((outdir / 'worlds').glob('summary_*.json'))]
    if expected_seeds is not None and sorted(g['info']['seed'] for g in groups) != sorted(expected_seeds):
        raise ValueError('Incomplete or unexpected world set')
    return [r for g in groups for r in g['rows']], [g['info'] for g in groups]


def select_development(cfg):
    rows, infos = read_rows(HERE / 'development', cfg['development_seeds'])
    selected, cells = {}, []
    for task in cfg['tasks']:
        for eps in cfg['radii']:
            candidates = []
            for budget in cfg['fixed_audit_budgets']:
                use = [r for r in rows if r['task'] == task and r['epsilon'] == eps and
                       r['arm'] == 'fixed' and r['fixed_audit_budget'] == budget]
                if len(use) != len(cfg['development_seeds']):
                    raise ValueError('Incomplete development candidate')
                candidates.append({'budget': budget, 'successes': sum(r['success'] for r in use),
                                   'mean_selection_score': float(np.mean([r['selection_score'] for r in use])),
                                   'mean_actual_tariff_fraction': float(np.mean([r['total_cost'] / r['census_tariff'] for r in use])),
                                   'mean_audit_count': float(np.mean([r['audit_count'] for r in use])),
                                   'mean_cpu_seconds': float(np.mean([r['cpu_seconds'] for r in use]))})
            winner = min(candidates, key=lambda r: (-r['successes'], r['mean_selection_score'],
                                                     r['mean_actual_tariff_fraction'], r['budget']))
            selected[key(task, eps)] = winner['budget']
            cells.append({'task': task, 'epsilon': eps, 'selected_budget': winner['budget'], 'candidates': candidates})
    summary = {'selected_budgets': selected, 'cells': cells, 'worlds': len(infos),
               'total_cpu_seconds': sum(r['complete_cpu_seconds'] for r in infos),
               'paid_records_bytes': sum(r['world_record_bytes'] for r in infos),
               'source_hashes': source_hashes(), 'config_sha256': digest(cfg),
               'selection_rule': cfg['development_selection'], 'selection_score_definition': cfg['selection_score']}
    write_json(HERE / 'development/selection.json', summary)
    write_json(HERE / 'development/all_rows.json', rows)
    return summary


def cp_interval(k, n, alpha=.05):
    if not n:
        return None
    return [0. if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1)),
            1. if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))]


def max_standardized_intervals(estimates, bootstraps):
    active = [i for i, (e, b) in enumerate(zip(estimates, bootstraps))
              if e is not None and b is not None and np.isfinite(b).all() and np.std(b, ddof=1) > 1e-14]
    out = [None for _ in estimates]
    if active:
        scales = {i: float(np.std(bootstraps[i], ddof=1)) for i in active}
        maxima = np.max(np.stack([np.abs(bootstraps[i] - estimates[i]) / scales[i] for i in active]), axis=0)
        critical = float(np.quantile(maxima, .95))
        for i in active:
            out[i] = [estimates[i] - critical * scales[i], estimates[i] + critical * scales[i]]
    else:
        critical = None
    return out, {'approximate': True, 'nominal_level': .95, 'estimable_nonconstant_contrasts': len(active),
                 'critical_value': critical, 'zero_variation_interval_policy': 'Report no interval; zero empirical variation is not certainty'}


def analyze_confirmation(cfg, frozen):
    outdir = HERE / 'confirmation'
    rows, infos = read_rows(outdir, cfg['confirmation_seeds'])
    seeds = cfg['confirmation_seeds']
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    boot = rng.integers(0, len(seeds), size=(cfg['bootstrap_replicates'], len(seeds)))
    cells, estimates, samples, all_estimates, all_samples = [], [], [], [], []
    for task in cfg['tasks']:
        for eps in cfg['radii']:
            lookup = {(r['arm'], r['seed']): r for r in rows if r['task'] == task and r['epsilon'] == eps}
            aa = [lookup['adaptive', s] for s in seeds]
            ff = [lookup['fixed', s] for s in seeds]
            sa, sf = np.array([r['success'] for r in aa]), np.array([r['success'] for r in ff])
            ca = np.array([r['total_cost'] / r['census_tariff'] for r in aa])
            cf = np.array([r['total_cost'] / r['census_tariff'] for r in ff])
            joint, difference = sa & sf, cf - ca
            n_joint = int(joint.sum())
            joint_estimate = float(difference[joint].mean()) if n_joint else None
            joint_sample = None
            if n_joint >= 2:
                den = joint[boot].sum(1)
                if den.min() > 0:
                    joint_sample = (difference[boot] * joint[boot]).sum(1) / den
            estimates.append(joint_estimate)
            samples.append(joint_sample)
            all_estimates.append(float(difference.mean()))
            all_samples.append(difference[boot].mean(1))
            adaptive_only, fixed_only = int((sa & ~sf).sum()), int((sf & ~sa).sum())
            discordant = adaptive_only + fixed_only
            arms = {}
            for name, use, success, cost in [('adaptive', aa, sa, ca), ('fixed', ff, sf, cf)]:
                arms[name] = {'successes': int(success.sum()), 'failures': int((~success).sum()),
                              'return_rate_exact_binomial_pointwise95': cp_interval(int(success.sum()), len(seeds)),
                              'mean_actual_tariff_fraction_all_worlds': float(cost.mean()),
                              'mean_actual_tariff_fraction_successful_worlds': float(cost[success].mean()) if success.any() else None,
                              'mean_paid_calibration_tariff_fraction': float(np.mean([r['audit_tariff'] / r['census_tariff'] for r in use])),
                              'mean_audits': float(np.mean([r['audit_count'] for r in use])),
                              'mean_cpu_seconds': float(np.mean([r['cpu_seconds'] for r in use])),
                              'mean_wall_seconds': float(np.mean([r['wall_seconds'] for r in use])),
                              'mean_logical_payload_bytes': float(np.mean([r['logical_payload_bytes'] for r in use])),
                              'returned_certificate_misses': sum(r['error_within_radius'] is False for r in use),
                              'channel_confidence_exclusions': sum(r['channel_true_hypotheses_retained'] is False for r in use)}
            cells.append({'task': task, 'epsilon': eps, 'worlds': len(seeds),
                          'fixed_audit_budget': frozen['selected_budgets'][key(task, eps)], 'arms': arms,
                          'paired_success': {'both': n_joint, 'adaptive_only': adaptive_only,
                                             'fixed_only': fixed_only, 'neither': int((~sa & ~sf).sum()),
                                             'adaptive_minus_fixed_return_fraction': float(sa.mean() - sf.mean()),
                                             'discordance_rate_exact_binomial_pointwise95': cp_interval(discordant, len(seeds)),
                                             'adaptive_win_fraction_among_discordances_exact95': cp_interval(adaptive_only, discordant),
                                             'exact_mcnemar_two_sided_p': float(binomtest(adaptive_only, discordant).pvalue) if discordant else 1.},
                          'fixed_minus_adaptive_actual_tariff_fraction_all_worlds': float(difference.mean()),
                          'all_world_cost_difference_pointwise_bootstrap95': np.quantile(difference[boot].mean(1), [.025, .975]).tolist(),
                          'joint_success_cost_difference_fraction': joint_estimate,
                          'joint_success_cost_difference_pointwise_bootstrap95': np.quantile(joint_sample, [.025, .975]).tolist() if joint_sample is not None else None,
                          'joint_success_cost_contrast_is_conditional': True,
                          'failed_requests_not_cost_savings': True})
    joint_intervals, joint_meta = max_standardized_intervals(estimates, samples)
    all_intervals, all_meta = max_standardized_intervals(all_estimates, all_samples)
    for i, cell in enumerate(cells):
        cell['joint_success_cost_difference_approx_simultaneous95'] = joint_intervals[i]
        cell['all_world_actual_cost_difference_approx_simultaneous95'] = all_intervals[i]
    result = {'study': cfg['study'], 'frozen_protocol_sha256': file_hash(HERE / 'protocol_frozen.json'),
              'source_hashes': source_hashes(), 'worlds': len(seeds), 'seeds': seeds, 'rows': len(rows), 'cells': cells,
              'conditional_cost_inference_family': joint_meta, 'separate_all_world_actual_cost_inference_family': all_meta,
              'return_rate_intervals': 'Exact binomial, pointwise; pairs and cross-cell dependence retained in cost bootstrap. No multiple-testing or equivalence claim for return rates.',
              'scope': 'All six prespecified cells retained. Actual tariff and development cap-penalized selection loss are distinct. Conditional joint-success cost comparisons describe the selected jointly successful population.',
              'compute_records': infos,
              'complete_world_cpu_seconds': sum(g['complete_cpu_seconds'] for g in infos),
              'paid_record_bytes': sum(g['world_record_bytes'] for g in infos), 'analyzed_utc': utc()}
    write_json(outdir / 'summary.json', result)
    write_json(outdir / 'all_rows.json', rows)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['development', 'freeze', 'confirmation', 'analyze'])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int, help='Development resource benchmark only; never confirmation')
    args = parser.parse_args()
    if args.workers not in (1, 2):
        raise ValueError('Frozen maximum is two workers')
    cfg = config()
    if args.mode == 'freeze':
        if (HERE / 'protocol_frozen.json').exists():
            raise ValueError('Frozen protocol already exists')
        selection = select_development(cfg)
        protocol = {'created_utc': utc(), 'config': cfg, 'selected_budgets': selection['selected_budgets'],
                    'development_selection_sha256': file_hash(HERE / 'development/selection.json'),
                    'source_hashes': source_hashes(), 'environment': environment(),
                    'confirmation_generated_before_freeze': False}
        if (HERE / 'confirmation').exists():
            raise ValueError('Confirmation directory must not exist before freeze')
        write_json(HERE / 'protocol_frozen.json', protocol)
        print(json.dumps({'frozen_protocol_sha256': file_hash(HERE / 'protocol_frozen.json'),
                          'selected_budgets': protocol['selected_budgets'],
                          'source_hashes_sha256': digest(protocol['source_hashes'])}), flush=True)
        return
    frozen = None
    if args.mode in ('confirmation', 'analyze'):
        frozen = json.loads((HERE / 'protocol_frozen.json').read_text())
        if frozen['source_hashes'] != source_hashes() or frozen['config'] != cfg:
            raise ValueError('Source or configuration differs from prospective freeze')
        authorization = json.loads((HERE / 'execution_authorization.json').read_text())
        if authorization['frozen_protocol_sha256'] != file_hash(HERE / 'protocol_frozen.json') or authorization['authorized'] is not True:
            raise ValueError('Root execution authorization does not match frozen protocol')
    if args.mode == 'analyze':
        summary = analyze_confirmation(cfg, frozen)
        print(json.dumps({'analyzed_worlds': summary['worlds'], 'rows': summary['rows']}))
        return
    if args.mode == 'confirmation' and args.limit is not None:
        raise ValueError('Confirmation is a complete 64-world run')
    stage = args.mode
    seeds = cfg[f'{stage}_seeds']
    if args.limit is not None:
        seeds = seeds[:args.limit]
    output = HERE / stage
    output.mkdir(parents=True, exist_ok=True)
    sh = source_hashes()
    manifest_path = output / 'run_manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old['source_hashes'] != sh or old['config'] != cfg:
            raise ValueError('Existing stage cannot be resumed with changed code/configuration')
    else:
        write_json(manifest_path, {'started_utc': utc(), 'source_hashes': sh, 'config': cfg,
                                  'environment': environment()})
    pending = []
    for seed in seeds:
        done = output / 'worlds' / f'summary_{seed}.json'
        if done.exists():
            record = json.loads(done.read_text())
            if record['info']['config_sha256'] != digest(cfg) or record['info']['source_hashes_sha256'] != digest(sh):
                raise ValueError('Completed world has different source or configuration')
            if record['info']['world_record_sha256'] != file_hash(output / 'worlds' / f'world_{seed}.jsonl.gz'):
                raise ValueError('Completed paid record checksum differs')
        else:
            pending.append((seed, cfg, stage, frozen['selected_budgets'] if frozen else None, str(output), sh))
    wall, cpu = time.perf_counter(), time.process_time()
    if args.workers == 1:
        infos = [run_world(payload) for payload in pending]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            infos = list(executor.map(run_world, pending))
    run = {'finished_utc': utc(), 'stage': stage, 'new_worlds': len(infos), 'workers': args.workers,
           'driver_wall_seconds': time.perf_counter() - wall,
           'driver_process_cpu_seconds': time.process_time() - cpu,
           'sum_new_world_cpu_seconds': sum(r['complete_cpu_seconds'] for r in infos)}
    write_json(output / f'execution_{time.time_ns()}.json', run)
    if args.mode == 'development' and args.limit is None:
        selection = select_development(cfg)
        print(json.dumps({'development_selected_budgets': selection['selected_budgets'], **run}), flush=True)
    elif args.mode == 'confirmation':
        summary = analyze_confirmation(cfg, frozen)
        print(json.dumps({'confirmation_worlds': summary['worlds'], 'rows': summary['rows'], **run}), flush=True)
    else:
        print(json.dumps(run), flush=True)


if __name__ == '__main__':
    main()
