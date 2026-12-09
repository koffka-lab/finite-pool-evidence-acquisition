#!/usr/bin/env python3
"""Reproduce all confirmation summaries into a new directory without acquisition.

Only small source files and saved world summaries are staged temporarily. The
completed confirmation directory is never modified and no provider is called.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='A new output directory; existing paths are refused')
    args = parser.parse_args()
    origin, source_root = study.HERE, study.ROOT
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(origin / 'confirmation'):
        raise ValueError('Choose a fresh directory outside completed confirmation records')
    frozen = json.loads((origin / 'protocol_frozen.json').read_text())
    if study.source_hashes() != frozen['source_hashes']:
        raise ValueError('Experiment source closure differs from the frozen protocol')
    original = json.loads((origin / 'confirmation/summary.json').read_text())
    original.pop('analyzed_utc', None)
    input_hashes = {}
    with tempfile.TemporaryDirectory(prefix='kais_saved_calibration_') as temporary:
        stage_root = Path(temporary)
        stage_here = stage_root / origin.relative_to(source_root)
        for relative, expected in frozen['source_hashes'].items():
            source, target = source_root / relative, stage_root / relative
            if study.file_hash(source) != expected:
                raise ValueError(f'Frozen source mismatch: {relative}')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        shutil.copy2(origin / 'protocol_frozen.json', stage_here / 'protocol_frozen.json')
        (stage_here / 'confirmation/worlds').mkdir(parents=True)
        for seed in frozen['config']['confirmation_seeds']:
            source = origin / 'confirmation/worlds' / f'summary_{seed}.json'
            data = json.loads(source.read_text())
            if data['info']['source_hashes_sha256'] != study.digest(frozen['source_hashes']):
                raise ValueError('Saved world refers to a different source closure')
            if data['info']['config_sha256'] != study.digest(frozen['config']):
                raise ValueError('Saved world refers to a different configuration')
            input_hashes[source.name] = study.file_hash(source)
            shutil.copy2(source, stage_here / 'confirmation/worlds' / source.name)
        study.HERE, study.ROOT = stage_here, stage_root
        reproduced = study.analyze_confirmation(frozen['config'], frozen)
        comparison = {k: v for k, v in reproduced.items() if k != 'analyzed_utc'}
        if comparison != original:
            raise ArithmeticError('Saved-result reproduction differs from the locked scientific summary')
        output.mkdir(parents=True)
        shutil.copy2(stage_here / 'confirmation/summary.json', output / 'summary.json')
        shutil.copy2(stage_here / 'confirmation/all_rows.json', output / 'all_rows.json')
    study.HERE, study.ROOT = origin, source_root
    fields = ['task', 'epsilon', 'fixed_audit_budget', 'adaptive_returns', 'fixed_returns',
              'joint_returns', 'adaptive_only', 'fixed_only', 'neither',
              'adaptive_actual_tariff_fraction_all_worlds', 'fixed_actual_tariff_fraction_all_worlds',
              'conditional_fixed_minus_adaptive_cost_fraction', 'conditional_approx_simultaneous95']
    with (output / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for c in reproduced['cells']:
            a, f, p = c['arms']['adaptive'], c['arms']['fixed'], c['paired_success']
            writer.writerow(dict(zip(fields, [c['task'], c['epsilon'], c['fixed_audit_budget'],
                a['successes'], f['successes'], p['both'], p['adaptive_only'], p['fixed_only'], p['neither'],
                a['mean_actual_tariff_fraction_all_worlds'], f['mean_actual_tariff_fraction_all_worlds'],
                c['joint_success_cost_difference_fraction'], c['joint_success_cost_difference_approx_simultaneous95']])))
    audit = {'passed': True, 'fresh_acquisitions': 0, 'locked_confirmation_files_modified': False,
             'worlds': reproduced['worlds'], 'policy_executions': reproduced['rows'],
             'cells': len(reproduced['cells']), 'source_hashes': frozen['source_hashes'],
             'source_hashes_sha256': study.digest(frozen['source_hashes']),
             'protocol_sha256': study.file_hash(origin / 'protocol_frozen.json'),
             'scientific_summary_sha256': study.digest(comparison),
             'input_world_summary_hashes': input_hashes,
             'helper_sha256': study.file_hash(Path(__file__)),
             'scope': 'Recomputed every outcome, paired bootstrap interval and exact binomial interval from saved world summaries; scientific summary equals the locked result except analysis timestamp.'}
    study.write_json(output / 'REPLAY_AUDIT.json', audit)
    print(json.dumps({'output': str(output), 'passed': True, 'worlds': audit['worlds'],
                      'policy_executions': audit['policy_executions'], 'fresh_acquisitions': 0}))


if __name__ == '__main__':
    main()
