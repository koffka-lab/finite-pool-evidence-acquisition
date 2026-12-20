"""Check numerical summaries against request and audit rows, standard library only."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev
import csv
import gzip
import math

RESULTS = Path(__file__).resolve().parent/'results'


def rows(filename):
    path = RESULTS/filename
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',newline='') as f:
        yield from csv.DictReader(f)


def near(lhs,rhs):
    if not math.isclose(float(lhs),float(rhs),abs_tol=1e-8,rel_tol=1e-10):
        raise ValueError(f'{lhs} differs from {rhs}')


def verify():
    locks = list(rows('requests.csv.gz'))
    near(len(locks),20736)
    errors, totals, group = defaultdict(list), defaultdict(list), defaultdict(list)
    for i,r in enumerate(locks):
        near(r['id'],i)
        near(r['seed'],881220001+i//324)
        near(r['loss'],100*abs(float(r['estimate'])-float(r['truth'])))
        near(int(r['spent'])+4600,r['with_bank'])
        if int(r['spent'])>int(r['budget']):
            raise ValueError('Initial overspend')
        errors[r['method'],r['cap']].append(float(r['loss']))
    near(len(errors),27)
    for r in rows('summary.csv'):
        values = errors[r['method'],r['cap']]
        near(len(values),768)
        near(r['mae'],fmean(values))
    for r in rows('mae_contrasts.csv'):
        near(r['difference'],fmean(errors[r['method'],r['cap']])-fmean(errors[r['base'],r['cap']]))
    for looks in ('1','5'):
        seen = set()
        for r in rows(f'audit_{looks}.csv.gz'):
            rid,eps = int(r['id']),float(r['epsilon'])
            if (rid,eps) in seen or eps not in (.05,.10,.20) or r['looks']!=looks:
                raise ValueError('Invalid audit key')
            seen.add((rid,eps))
            lock = locks[rid]
            est = float(lock['estimate'])
            radius = max(est-int(r['lo'])/146,int(r['hi'])/146-est)
            near(radius,r['radius'])
            success,misses,cost = map(int,(r['success'],r['misses'],r['tariff']))
            if abs(radius-eps)>1e-9:
                near(success,radius<=eps)
            near(misses,success and float(lock['loss'])>100*eps+1e-9)
            near(cost,int(lock['spent'])+40*int(r['sample']))
            if cost>4380 or (not success and cost+40<=4380):
                raise ValueError('Follow-up cost')
            receipt = success,misses,cost
            totals[looks,r['epsilon']].append(receipt)
            group[looks,r['epsilon'],lock['method'],lock['cap']].append(receipt)
        near(len(seen),62208)
    for filename,summary,keys in [('schedule_totals.csv',totals,['looks','epsilon']),
                                   ('schedule.csv',group,['looks','epsilon','method','cap'])]:
        for r in rows(filename):
            values = summary[tuple(r[k] for k in keys)]
            successes,misses,costs = zip(*values)
            near(r['requests'],len(values))
            near(r['returns'],sum(successes))
            near(r['misses'],sum(misses))
            near(r['spent'],fmean(costs))
    paired = defaultdict(list)
    for r in rows('stress_by_seed.csv.gz'):
        sample = 'expanded' if int(r['seed'])>=881220001 else 'original'
        paired[sample,r['cap']].append(float(r['uniform'])-float(r['calibrated']))
    for r in rows('stress.csv'):
        values = paired[r['sample'],r['cap']]
        near(r['seeds'],len(values))
        near(r['difference'],fmean(values))
        near(r['mcse'],stdev(values)/math.sqrt(len(values)))
    print('Checked 20,736 estimates, 124,416 follow-up decisions and both stress samples.')


if __name__=='__main__':
    verify()
