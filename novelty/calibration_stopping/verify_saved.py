#!/usr/bin/env python3
"""Audit saved ledgers and optionally replay decisions from paid receipts only.

The replay provider has no tool generator, latent label field, or true-channel
field. It can reveal only the next already purchased audit in the saved ledger.
No fresh acquisition is performed by this script.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from fixed_budget import core, fixed_calibration_plan, _fixed_executor
from study import HERE, canonical, config, digest, file_hash, read_rows, source_hashes, write_json
from stochastic_evidence import AuditReceipt


class PaidReceiptReplay:
    def __init__(self, X, menu, seed, saved):
        self.X_by_client, self.menu, self.epoch = X, menu, 0
        self.ledger, self._known = [], [dict() for _ in X]
        self.remaining_receipts = [r for r in saved['ledger'] if r.get('phase') == 'audit']
        self.position = 0
        self.store_id = hashlib.sha256(f'{menu.sha256}/{seed}/0'.encode()).hexdigest()[:24]

    def known(self, i):
        return dict(self._known[i])

    def remaining(self, i):
        return np.asarray([j for j in range(len(self.X_by_client[i])) if j not in self._known[i]], int)

    def audit(self, i, j, a):
        if self.position + 2 > len(self.remaining_receipts):
            raise AssertionError('Planner requested an audit absent from the paid ledger')
        gold, tool = self.remaining_receipts[self.position:self.position + 2]
        assert gold['operation'] == 'gold' and tool['operation'] == 'tool'
        assert gold['client'] == tool['client'] == i
        assert gold['ids'] == tool['ids'] == [j] and tool['source'] == a
        is_new = j not in self._known[i]
        self._known[i][j] = int(gold['labels'][0])
        self.ledger.extend([gold, tool])
        self.position += 2
        return AuditReceipt(i, j, a, int(gold['labels'][0]), int(tool['outcomes'][0]),
                            int(tool['call_ids'][0]), self.store_id, 0, True, True,
                            is_new, float(gold['price']), float(tool['price']), self.menu.sha256)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['development', 'confirmation'], required=True)
    parser.add_argument('--deep-seed', type=int)
    args = parser.parse_args()
    cfg = config()
    output = HERE / args.stage
    rows, infos = read_rows(output, cfg[f'{args.stage}_seeds'])
    expected = {r['scientific_record_sha256']: r for r in rows}
    checked, deep, violations = 0, 0, 0
    for info in infos:
        path = output / 'worlds' / f"world_{info['seed']}.jsonl.gz"
        assert file_hash(path) == info['world_record_sha256']
        assert info['config_sha256'] == digest(cfg)
        assert info['source_hashes_sha256'] == digest(source_hashes())
        public = None
        with gzip.open(path, 'rt') as stream:
            meta = json.loads(next(stream))
            if info['seed'] == args.deep_seed:
                X, p, menu, _, _, generated = core.make_world(info['seed'], cfg)
                assert generated['feature_hash'] == meta['feature_hash']
                public = (X, p, menu)
            for line in stream:
                item = json.loads(line)
                r = item['result']
                assert digest(r) == item['scientific_sha256']
                row = expected[item['scientific_sha256']]
                assert r['fixed_feature_hash'] == meta['feature_hash']
                assert r['target_hash'] == meta['target_hashes'][r['task']]
                assert abs(sum(x['price'] for x in r['ledger']) - r['total_cost']) < 1e-7
                assert r['total_cost'] <= r['cumulative_cap'] + 1e-7
                audits = sum(x['price'] for x in r['audits'])
                expected_cost = audits + (r['production_planned_cost'] if r['success'] else 0.)
                assert abs(expected_cost - r['total_cost']) < 1e-7
                assert row['audit_count'] == len(r['audits'])
                assert abs(row['audit_tariff'] - audits) < 1e-7
                assert row['success'] == r['success']
                if r['success']:
                    assert r['radius'] <= r['epsilon'] + 1e-10
                    assert r['moment'] is not None
                else:
                    assert r['moment'] is None and not r['streams']
                violations += int(r['error_within_radius'] is False)
                if public is not None and (args.stage == 'confirmation' or r['arm'] == 'adaptive' or r['fixed_audit_budget'] in (0, 64)):
                    X, p, menu = public
                    C = menu.coarse if r['task'] == 'coarse' else np.eye(menu.K)
                    cache = core.CorrectionCache(menu, C)
                    replay = PaidReceiptReplay(X, menu, info['seed'], r)
                    runseed = info['seed'] + round(r['epsilon'] * 10000) + (0 if r['task'] == 'coarse' else 100000)
                    if r['arm'] == 'adaptive':
                        result = core.plan_channel_policy(replay, p, C, cache, 'shared', r['epsilon'], cfg, runseed)
                    else:
                        result = fixed_calibration_plan(replay, p, C, cache, 'shared', r['epsilon'],
                                                        {**cfg, 'fixed_audit_budget': r['fixed_audit_budget']}, runseed)
                    assert replay.position == len(replay.remaining_receipts)
                    assert canonical(result[0]) == canonical(r['local_plans'])
                    assert canonical(result[2]) == canonical(r['audits'])
                    assert canonical(result[3]) == canonical(r['supports'])
                    deep += 1
                checked += 1
    assert checked == len(rows)
    assert _fixed_executor.__code__ is core.execute_policy.__code__
    report = {'stage': args.stage, 'worlds': len(infos), 'paid_records_checked': checked,
              'checks': ['scientific-record and archive hashes', 'common feature and target hashes',
                         'complete tariff ledger', 'caps', 'frozen production tariff',
                         'failure has no production', 'summary/receipt agreement',
                         'fixed arm uses unchanged upstream executor bytecode'],
              'paid_receipt_only_decision_replays': deep, 'replay_seed': args.deep_seed,
              'replay_scope': ('Both selected arms for every task/radius in the selected confirmation world' if args.stage == 'confirmation' else 'Adaptive, zero budget and maximum budget for every task/radius in the selected development world') + '; next requested action and complete terminal plans must match saved records',
              'returned_certificate_misses_recorded': violations,
              'source_hashes_sha256': digest(source_hashes()), 'passed': True}
    write_json(output / 'SAVED_RECORDS_AUDIT.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
