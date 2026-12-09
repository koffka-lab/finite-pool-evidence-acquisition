#!/usr/bin/env python3
"""Render complete manuscript-ready outputs from frozen saved outcomes only."""
from __future__ import annotations
import csv
import json
from pathlib import Path

from study import HERE, file_hash, write_json


def percent(x, digits=3):
    return '--' if x is None else f'{100*x:.{digits}f}'


def interval(x, digits=3):
    return '--' if x is None else f'[{percent(x[0], digits)}, {percent(x[1], digits)}]'


def main():
    summary = json.loads((HERE / 'confirmation/summary.json').read_text())
    rows = json.loads((HERE / 'confirmation/all_rows.json').read_text())
    development = json.loads((HERE / 'development/selection.json').read_text())
    frozen = json.loads((HERE / 'protocol_frozen.json').read_text())
    report = HERE / 'report'
    report.mkdir(exist_ok=True)
    methods = r'''\paragraph{Matched calibration-stopping comparison.}
We isolate the calibration stopping decision by comparing the existing
controller with a fixed audit-budget policy under the same supplied channel
dictionary, task-equivalence action ranking, source options, tariffs,
confidence construction, terminal decoder library and gold fallback.
Both procedures calibrate first and freeze production before observing its
outcomes. The fixed policy omits the adaptive optimistic terminal-cost
stopping tests and instead purchases at most a selected number of audits per
client, subject to the same 64-audit and calibration-tariff caps. It stops
if no affordable positive-information action exists. The candidate counts
are 0, 4, 8, 16, 24, 32, 48 and 64; zero permits immediate gold fallback.
This is a matched stopping-rule intervention, not a globally optimized
calibration policy or an implementation of an unrestricted covariance allocator.

Twelve development worlds select a budget separately for each of the six
task/radius cells. Selection first maximizes certified returns, then minimizes
a score equal to actual census-normalized tariff on success and the full
0.25 cap on failure, then actual tariff, with smaller budget breaking remaining
ties. The failure penalty is a selection loss, not actual expenditure.
Both tasks select 48 audits/client at radius 0.05 and 64 at radii 0.10 and
0.20. These settings, the complete protocol and source hashes are frozen
before generating 64 independent confirmation worlds. Only the first epoch
is evaluated, preserving the original failure funding. Radius 0.10 is the
prespecified mechanism regime motivated by the previously observed study;
the entire original radius grid remains in the results.

We report paired returns and actual tariff including failed requests.
Cost contrasts among jointly successful worlds are explicitly conditional.
Twenty thousand whole-world paired bootstrap samples give approximate
simultaneous 95\% intervals across the estimable conditional cost
contrasts in the six-cell family; a sparse joint-success cell remains
descriptive. This is not an exact finite-sample guarantee. Return-rate and
discordance intervals use pointwise exact binomial calculations. CPU,
elapsed time and logical payload are reported separately from tariff.
'''
    (report / 'calibration_stopping_methods.tex').write_text(methods)
    table = [r'\begin{table}[t]', r'\centering\scriptsize\setlength{\tabcolsep}{3pt}',
             r'\caption{All matched stopping-rule confirmation outcomes on 64 new worlds per cell. A/F denote adaptive/fixed-budget calibration. Costs are mean actual paid tariff as a percentage of census, including failed requests. The final column is fixed minus adaptive tariff among the $n_{\cap}$ jointly successful worlds, in census percentage points, with approximate simultaneous 95\% bootstrap intervals for the five estimable contrasts in the prespecified six-cell family. Fine at radius 0.05 has only three joint successes and no reported interval. A cheaper failed request is not a saving.}',
             r'\label{tab:calibration-stopping-confirmation}',
             r'\begin{tabular}{@{}lrrrrrl@{}}', r'\toprule',
             r'Task & $\varepsilon$ & Fixed audits/client & Returns A/F & Cost A/F (\%) & $n_{\cap}$ & Conditional difference [95\%] \\', r'\midrule']
    csv_rows = []
    for c in summary['cells']:
        a, f, pair = c['arms']['adaptive'], c['arms']['fixed'], c['paired_success']
        table.append(f"{c['task'].capitalize()} & {c['epsilon']:.2f} & {c['fixed_audit_budget']} & "
                     f"{a['successes']}/{f['successes']} & {percent(a['mean_actual_tariff_fraction_all_worlds'])}/{percent(f['mean_actual_tariff_fraction_all_worlds'])} & "
                     f"{pair['both']} & {percent(c['joint_success_cost_difference_fraction'])} {interval(c['joint_success_cost_difference_approx_simultaneous95'])} " + r'\\')
        csv_rows.append({'task': c['task'], 'epsilon': c['epsilon'], 'fixed_budget': c['fixed_audit_budget'],
                         'adaptive_successes': a['successes'], 'fixed_successes': f['successes'],
                         'both_success': pair['both'], 'adaptive_only': pair['adaptive_only'],
                         'fixed_only': pair['fixed_only'], 'neither': pair['neither'],
                         'adaptive_actual_cost_percent_census': 100*a['mean_actual_tariff_fraction_all_worlds'],
                         'fixed_actual_cost_percent_census': 100*f['mean_actual_tariff_fraction_all_worlds'],
                         'conditional_difference_percentage_points': None if c['joint_success_cost_difference_fraction'] is None else 100*c['joint_success_cost_difference_fraction'],
                         'conditional_approx_simultaneous95_percentage_points': interval(c['joint_success_cost_difference_approx_simultaneous95']),
                         'adaptive_return_rate_pointwise_exact95': str(a['return_rate_exact_binomial_pointwise95']),
                         'fixed_return_rate_pointwise_exact95': str(f['return_rate_exact_binomial_pointwise95'])})
    table += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    (report / 'calibration_stopping_results_table.tex').write_text('\n'.join(table))
    with (report / 'confirmation_outcomes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader(); writer.writerows(csv_rows)
    resource_table = [r'\begin{table}[t]', r'\centering\small\setlength{\tabcolsep}{3pt}',
                      r'\caption{Mean per-request resources in all 64 confirmation worlds. A/F denote adaptive/fixed-budget calibration. Acquisition tariff, process CPU and logical provider payload are distinct quantities.}',
                      r'\label{tab:calibration-stopping-resources}',
                      r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
                      r'Task & $\varepsilon$ & Audits A/F & Calibration tariff (\%) A/F & CPU seconds A/F & Payload kB A/F \\', r'\midrule']
    for c in summary['cells']:
        a, f = c['arms']['adaptive'], c['arms']['fixed']
        resource_table.append(f"{c['task'].capitalize()} & {c['epsilon']:.2f} & {a['mean_audits']:.1f}/{f['mean_audits']:.1f} & "
                              f"{percent(a['mean_paid_calibration_tariff_fraction'])}/{percent(f['mean_paid_calibration_tariff_fraction'])} & "
                              f"{a['mean_cpu_seconds']:.3f}/{f['mean_cpu_seconds']:.3f} & "
                              f"{a['mean_logical_payload_bytes']/1000:.1f}/{f['mean_logical_payload_bytes']/1000:.1f} " + r'\\')
    resource_table += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    (report / 'calibration_stopping_resources_table.tex').write_text('\n'.join(resource_table))
    candidates = []
    for c in development['cells']:
        for candidate in c['candidates']:
            candidates.append({'task': c['task'], 'epsilon': c['epsilon'],
                               'selected': candidate['budget'] == c['selected_budget'], **candidate})
    with (report / 'all_development_candidates.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[0]))
        writer.writeheader(); writer.writerows(candidates)
    mechanisms = []
    for cell in summary['cells']:
        a, f = cell['arms']['adaptive'], cell['arms']['fixed']
        lookup = {(r['seed'], r['arm']): r for r in rows
                  if r['task'] == cell['task'] and r['epsilon'] == cell['epsilon']}
        pairs = [(lookup[seed, 'adaptive'], lookup[seed, 'fixed']) for seed in summary['seeds']]
        joint = [(ar, fr) for ar, fr in pairs if ar['success'] and fr['success']]
        costs = [(fr['production_planned_cost'] - ar['production_planned_cost'])
                 for ar, fr in joint]
        item = {'task': cell['task'], 'epsilon': cell['epsilon'],
                'analysis_status': 'Descriptive saved-record decomposition; no new inferential family',
                'joint_worlds': len(joint),
                'joint_worlds_with_different_source_selection': sum(ar['production_sources'] != fr['production_sources'] for ar, fr in joint),
                'joint_worlds_with_different_production_tariff': sum(abs(v) > 1e-9 for v in costs),
                'max_absolute_production_tariff_difference': max(map(abs, costs)) if costs else None,
                'joint_mean_calibration_difference_percentage_points': npmean([(fr['audit_tariff'] - ar['audit_tariff']) / ar['census_tariff'] * 100 for ar, fr in joint]) if joint else None,
                'joint_mean_production_difference_percentage_points': npmean([(fr['production_planned_cost'] - ar['production_planned_cost']) / ar['census_tariff'] * 100 for ar, fr in joint]) if joint else None,
                'relative_audit_reduction_percent': 100*(1-a['mean_audits']/f['mean_audits']),
                'relative_CPU_reduction_percent': 100*(1-a['mean_cpu_seconds']/f['mean_cpu_seconds']),
                'relative_logical_payload_reduction_percent': 100*(1-a['mean_logical_payload_bytes']/f['mean_logical_payload_bytes']),
                'relative_tariff_saving_percent_when_all_worlds_jointly_succeed': (100*(1-a['mean_actual_tariff_fraction_all_worlds']/f['mean_actual_tariff_fraction_all_worlds']) if len(joint) == len(summary['seeds']) else None)}
        mechanisms.append(item)
    write_json(report / 'descriptive_mechanism_decomposition.json', mechanisms)
    resources = {}
    for stage in ('development', 'confirmation'):
        executions = [json.loads(p.read_text()) for p in sorted((HERE / stage).glob('execution_*.json'))]
        resources[stage] = {'driver_wall_seconds_sum': sum(e['driver_wall_seconds'] for e in executions),
                            'sum_world_cpu_seconds': sum(e['sum_new_world_cpu_seconds'] for e in executions),
                            'driver_process_cpu_seconds_sum': sum(e['driver_process_cpu_seconds'] for e in executions),
                            'execution_invocations': len(executions)}
    resources['confirmation'].update(policy_cpu_seconds=sum(r['cpu_seconds'] for r in rows),
                                      mean_setup_cpu_seconds_per_world=float(npmean([r['setup_cpu_seconds'] for r in summary['compute_records']])),
                                      paid_record_bytes=summary['paid_record_bytes'])
    resources['development']['paid_record_bytes'] = development['paid_records_bytes']
    write_json(report / 'resource_accounting.json', resources)
    text = ['# Matched calibration stopping: complete confirmation results', '',
            'All six declared cells and both selected policies are retained. The two policies differ in calibration stopping; the fixed arm is development selected and is not claimed globally optimal. Both use the same original audit-ranking rule and certified terminal library. This experiment is separate from the exact finite-policy theoretical frontier.', '',
            '| Task | Radius | Fixed count/client | Returns adaptive/fixed | Both | Adaptive only | Fixed only | Neither | Actual cost % census adaptive/fixed | Conditional fixed−adaptive cost pp (simultaneous 95%) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in summary['cells']:
        a, f, p = c['arms']['adaptive'], c['arms']['fixed'], c['paired_success']
        text.append(f"| {c['task']} | {c['epsilon']:.2f} | {c['fixed_audit_budget']} | {a['successes']}/{f['successes']} | {p['both']} | {p['adaptive_only']} | {p['fixed_only']} | {p['neither']} | {percent(a['mean_actual_tariff_fraction_all_worlds'])}/{percent(f['mean_actual_tariff_fraction_all_worlds'])} | {percent(c['joint_success_cost_difference_fraction'])} {interval(c['joint_success_cost_difference_approx_simultaneous95'])} |")
    text += ['', 'The cost intervals above condition on both methods returning a certificate. When return counts differ, the all-world cost means must not be read as a pure efficiency ranking. Exact pointwise return-rate and discordance uncertainty is in confirmation/summary.json and confirmation_outcomes.csv. The cap-penalized score was used only for development selection; it is not an acquisition-cost outcome.', '',
             f"Development used {resources['development']['sum_world_cpu_seconds']:.3f} summed world process CPU seconds and {resources['development']['driver_wall_seconds_sum']:.3f} summed driver wall seconds. Confirmation used {resources['confirmation']['sum_world_cpu_seconds']:.3f} summed world process CPU seconds and {resources['confirmation']['driver_wall_seconds_sum']:.3f} driver wall seconds. These include world setup, evaluation and saved records; policy-only confirmation CPU totals {resources['confirmation']['policy_cpu_seconds']:.3f} seconds.", '',
             f"Frozen protocol SHA256: `{summary['frozen_protocol_sha256']}`. Development: 12 worlds, 648 policy executions. Confirmation: {summary['worlds']} new worlds, {summary['rows']} policy executions. All paid records are retained in compressed form.", '']
    (report / 'RESULTS.md').write_text('\n'.join(text))
    with (report / 'RESULTS.md').open('a') as stream:
        stream.write('\n## Descriptive resource and mechanism decomposition\n\n')
        stream.write('| Task | Radius | Relative tariff reduction | Audit reduction | CPU reduction | Joint worlds with changed production sources/tariffs |\n|---|---:|---:|---:|---:|---:|\n')
        for m in mechanisms:
            saving = m['relative_tariff_saving_percent_when_all_worlds_jointly_succeed']
            stream.write(f"| {m['task']} | {m['epsilon']:.2f} | {'Not a comparable all-world saving' if saving is None else f'{saving:.3f}%'} | {m['relative_audit_reduction_percent']:.3f}% | {m['relative_CPU_reduction_percent']:.3f}% | {m['joint_worlds_with_different_source_selection']}/{m['joint_worlds_with_different_production_tariff']} of {m['joint_worlds']} |\n")
        stream.write('\nAt radii 0.10 and 0.20, both policies have identical production source choices and identical production tariffs in every paired world. Their tariff differences come entirely from calibration expenditure. This is a descriptive decomposition of saved acquisitions, with no new inference family. The strict-radius fine result changes production choices and favors the fixed arm on its three jointly successful worlds.\n')
    write_json(report / 'RENDER_PROVENANCE.json', {'input_summary_sha256': file_hash(HERE / 'confirmation/summary.json'),
                                                'input_rows_sha256': file_hash(HERE / 'confirmation/all_rows.json'),
                                                'protocol_sha256': file_hash(HERE / 'protocol_frozen.json'),
                                                'files': [p.name for p in sorted(report.iterdir()) if p.name != 'RENDER_PROVENANCE.json']})
    print(json.dumps({'report_directory': str(report), 'cells': len(summary['cells']), 'rows': summary['rows']}))


def npmean(values):
    return sum(values) / len(values)


if __name__ == '__main__':
    main()
