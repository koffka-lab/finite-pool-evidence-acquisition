#!/usr/bin/env python3
"""Exact finite analogue of the restricted moment-certificate terminal rule.

This does not relabel a posterior-threshold greedy rule as the large controller.
The finite analogue retains SRS, the same second-moment/Markov radius, a
single-source terminal library and the current-pool perfect-channel audit test.
The comparison exposes its conservative admissibility relative to worldwise risk.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import taskmoment_query_complexity_prototype_20261208 as base


def finite_analogue(cfg):
    cached=set(map(int,cfg['cached_gold']))
    remaining=[i for i,w in enumerate(cfg['weights']) if abs(w)>0 and i not in cached]
    # A publicly zero-weight case contributes identically zero without a label.
    M=len(remaining)
    x=np.array([M*cfg['weights'][i] for i in remaining])
    meanx2=float(np.mean(x*x)) if M else 0.
    delta,eps=cfg['delta'],cfg['epsilon']
    candidates=[]
    for n in range(1,M+1):
        variance=meanx2*(M-n)/(n*(M-1)) if M>1 else 0.
        candidates.append({'source':'gold','n':n,'variance_bound':variance,
                           'radius':math.sqrt(variance/delta),'admissible':math.sqrt(variance/delta)<=eps+1e-12})
    prices={a['case']:a['cost'] for a in cfg['actions'] if a['kind']=='gold'}
    chosen=next(r for r in candidates if r['admissible']) if M else {'n':0,'radius':0.,'variance_bound':0.}
    # All declared instances force a census in this exact restricted rule.
    if chosen['n']!=M:raise AssertionError('Unexpected noncensus case; implement exact SRS policy evaluation before proceeding')
    weak={a['case']:a for a in cfg['actions'] if a['kind']=='weak' and not a.get('calibration')}
    perfect_channel=[]
    if all(i in weak for i in remaining) and M:
        noise=max(weak[i]['error']*(1-weak[i]['error'])/(1-2*weak[i]['error'])**2 for i in remaining)
        for n in range(1,M+1):
            between=meanx2*(M-n)/(n*(M-1)) if M>1 else 0.
            variance=between+meanx2*noise/n
            perfect_channel.append({'n':n,'variance_bound':variance,'radius':math.sqrt(variance/delta),
                                    'admissible':math.sqrt(variance/delta)<=eps+1e-12})
    if any(r['admissible'] for r in perfect_channel):
        raise AssertionError('An informative audit branch requires implementation before comparison')
    cost=float(sum(prices[i] for i in remaining))
    if cost>cfg['budget']:raise AssertionError('Census exceeds branch budget')
    errors=[]
    for world in cfg['worlds']:
        returned=sum(cfg['weights'][i]*world['labels'][i] for i in remaining)
        returned+=sum(cfg['weights'][int(i)]*y for i,y in cfg['cached_gold'].items())
        errors.append(float(abs(returned-world['target'])>eps+1e-12))
    return {'expected_incremental_cost':cost,'expected_total_including_fixed_cache':cost+cfg['cached_cost_already_paid'],
            'world_costs':[cost]*len(cfg['worlds']),'world_errors':errors,'terminal_radius':chosen['radius'],
            'gold_cases':remaining,'gold_count_candidates':candidates,
            'perfect_channel_weak_candidates':perfect_channel,
            'audits':0,'policy':'Known exact gold contribution plus essential gold census',
            'reason':'No weak terminal plan meets the requested Markov radius even with the channel supplied; the current-pool perfect-channel audit score cannot improve the admissible census.',
            'guarantee_class':'The particular zero-defect decoder / SRS / second-moment-Markov admissibility rule; excludes biased interval centers and risk-budgeted randomized census. General worldwise-valid estimators can themselves supply radius epsilon.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();started=time.perf_counter();rows=[]
    for cfg in base.configuration_roster():
        analogue=finite_analogue(cfg)
        exact=base.solve_exact(cfg,'mixed')
        gold=base.solve_exact(cfg,'gold_only')
        row={'name':cfg['name'],'configuration':cfg,'restricted_certificate_analogue':analogue,
             'exact_common_policy':exact,'exact_gold_only_policy':gold,
             'cost_gap':analogue['expected_incremental_cost']-exact['expected_incremental_cost'],
             'cost_ratio':analogue['expected_incremental_cost']/exact['expected_incremental_cost']}
        rows.append(row)
    result={'rows':rows,'elapsed_seconds':time.perf_counter()-started,
            'all_seven_prespecified_instances_retained':True,
            'comparison_scope':'Exact evaluation of an explicit finite analogue: the restricted zero-defect/SRS/second-moment-Markov rule versus unrestricted worldwise risk. This is not the original large-feature implementation and not a separation between certification in general and worldwise risk.',
            'finding':'The particular zero-defect, single-source, second-moment-Markov certificate analogue selects essential gold censuses and is costlier in all seven instances. These gaps concern its library and planning restrictions, not a fundamental distinction between certification in general and worldwise risk. Exact risk evaluation can certify the LP policies themselves.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    for r in rows:
        print(r['name'],r['restricted_certificate_analogue']['expected_incremental_cost'],r['exact_common_policy']['expected_incremental_cost'],r['cost_ratio'])


if __name__=='__main__':main()
