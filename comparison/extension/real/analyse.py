"""Rebuild every summary cell from the individual requests, including failures."""
from digits import DESIGN, N, GOLD, HERE, write
import argparse
import csv
from pathlib import Path

from scipy.stats import binomtest
import numpy as np


def pct(x):
    return 100 * x / (N * GOLD)


def pointwise(count, n):
    ci = binomtest(count, n).proportion_ci(confidence_level=.95, method='exact')
    return ci.low, ci.high


def group(source, solver, cells, pairs):
    with (source / solver / 'requests.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == DESIGN['seeds']*len(DESIGN['scenarios'])*len(DESIGN['native'])
    for mode, price, cap in DESIGN['scenarios']:
        key = dict(solver=solver, mode=mode, price=price, cap=cap)
        block = [r for r in rows if all(r[k] == str(v) for k, v in key.items())]
        success, bills = {}, {}
        for arm in DESIGN['native']:
            arms = [r for r in block if r['arm'] == arm]
            assert [int(r['seed']) for r in arms] == list(range(
                DESIGN['seed_first'], DESIGN['seed_first']+DESIGN['seeds']))
            nr = len(arms)
            def col(k):
                return np.asarray([float(r[k]) if r[k] else np.nan for r in arms])
            yes = success[arm] = col('returned').astype(bool)
            n = int(yes.sum())
            misses = int(sum(col('miss')))
            lo, hi = pointwise(misses, nr)
            retlo, rethi = pointwise(n, nr)
            bill = bills[arm] = pct(col('tariff'))
            wrong = col('wrong_bits')[yes] > 0
            spent = pct(col('audit'))
            with_history = (517*100/N if mode == 'learned' and arm != 'gold' else 0)
            selected = np.stack([col('s0')[yes], col('s1')[yes]])
            cells.append(dict(**key, arm=arm, draws=nr, returns=n, missed=misses,
                bound_violations=int(sum(col('violation'))), wrong_decoder_requests=int(sum(wrong)),
                miss_low=lo, miss_high=hi, return_low=retlo, return_high=rethi,
                tariff_pct=bill.mean(), audit_pct=spent.mean(), production_pct=pct(col('production')).mean(),
                audit_count=col('audits').mean(), paid_gold=col('gold').mean(), paid_weak=col('tools').mean(),
                incl_history_pct=bill.mean()+with_history, failure_tariff_pct=bill[~yes].mean() if n<nr else '',
                mean_error=col('error')[yes].mean() if n else '',
                max_error=col('error')[yes].max() if n else '',
                **{f'client_blocks_source_{j}':int((selected==j).sum()) for j in range(-1,4)}))
        for arm in ('fixed', 'gold'):
            joint = success['adaptive'] & success[arm]
            advantage = (bills[arm]-bills['adaptive'])[joint]
            pairs.append(dict(**key, comparator=arm, jointly_return=int(joint.sum()),
                adaptive_only=int(sum(success['adaptive'] & ~success[arm])),
                comparator_only=int(sum(success[arm] & ~success['adaptive'])),
                neither=int(sum(~success[arm] & ~success['adaptive'])),
                difference_pp=advantage.mean() if joint.any() else '',
                difference_mcse_pp=advantage.std(ddof=1)/np.sqrt(len(advantage)) if joint.sum()>1 else '',
                relative_pct=100*advantage.mean()/bills[arm][joint].mean() if joint.any() else ''))


def analyze(source, out):
    cells, pairs = [], []
    for solver in ('native', 'centered'):
        group(source, solver, cells, pairs)
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'cells.csv', cells)
    write(out / 'paired.csv', pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', type=Path, default=HERE)
    args = parser.parse_args()
    analyze(args.source, args.output)
