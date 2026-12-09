#!/usr/bin/env python3
"""Independent exhaustive finite-population verification, not Monte Carlo."""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


def stream_law(X,y,C,Qs,Ds,lam,n,kind,scale):
    M=len(y);law=[]
    active=range(len(Qs)) if kind=='residual' else (int(kind),)
    for sample in itertools.combinations(range(M),n):
        for draws in itertools.product(range(2),repeat=n*len(tuple(active))):
            probability=1/math.comb(M,n)
            out=np.zeros((2,2));at=0
            for j in sample:
                value=C[:,y[j]].copy() if kind=='residual' else np.zeros(2)
                for a in active:
                    u=draws[at];at+=1
                    probability*=Qs[a][u,y[j]]
                    value += (-1 if kind=='residual' else 1)*lam[a]*Ds[a][:,u]
                out+=np.outer(value,X[j])*scale/n
            law.append((probability,out))
    return law


def stats(law):
    p=sum(v[0] for v in law)
    mean=sum(prob*value for prob,value in law)
    variance=sum(prob*np.sum((value-mean)**2) for prob,value in law)
    return p,mean,float(variance)


def verify():
    # Deliberately unequal feature norms, signed powers and imperfect decoders.
    X=np.array([[1.,.2],[.7,-.5],[.4,.8]])
    y=np.array([0,1,0]);C=np.eye(2)
    Qs=[np.array([[.8,.3],[.2,.7]]),np.array([[.6,.2],[.4,.8]])]
    Ds=[np.array([[1.1,-.1],[-.1,1.1]]),np.array([[.8,.2],[.2,.8]])]
    lam=np.array([.8,-.35]);counts=[2,2,1]
    p,alpha=.7,.6;scale=p*alpha;M=len(y)
    laws=[stream_law(X,y,C,Qs,Ds,lam,counts[0],'residual',scale)]
    laws += [stream_law(X,y,C,Qs,Ds,lam,counts[a+1],a,scale) for a in range(2)]
    all_stats=[stats(law) for law in laws]
    target=scale/M * C[:,y] @ X
    joint=[]
    for parts in itertools.product(*laws):
        probability=math.prod(v[0] for v in parts)
        value=sum(v[1] for v in parts)
        joint.append((probability,value))
    mass,mean,variance=stats(joint)
    mus=[D@Q for D,Q in zip(Ds,Qs)]
    noises=[np.sum(D*D,axis=0)@Q-np.sum(mu*mu,axis=0) for D,Q,mu in zip(Ds,Qs,mus)]
    conditional_means=[C-sum(l*mu for l,mu in zip(lam,mus))]
    conditional_means += [l*mu for l,mu in zip(lam,mus)]
    conditional_noise=[sum(l*l*w for l,w in zip(lam,noises))]
    conditional_noise += [l*l*w for l,w in zip(lam,noises)]
    exact_parts=[];upper_parts=[]
    for n,mu,w in zip(counts,conditional_means,conditional_noise):
        finite=np.stack([np.outer(mu[:,y[j]],X[j]) for j in range(M)])
        centered=finite-finite.mean(0)
        between=(M-n)/(n*(M-1))*np.mean(np.sum(centered**2,axis=(1,2)))
        within=sum(np.sum(X[j]**2)*w[y[j]] for j in range(M))/(n*M)
        exact_parts.append(scale**2*(between+within))
        upper=scale**2*np.mean(np.sum(X**2,axis=1))*(
            (M-n)/(n*(M-1))*np.sum(mu*mu,axis=0).max()+w.max()/n)
        upper_parts.append(float(upper))
    assertions={
        'joint_probability_one':abs(mass-1)<1e-12,
        'unbiased_matrix_moment':float(np.max(abs(mean-target)))<1e-12,
        'each_stream_probability_one':all(abs(v[0]-1)<1e-12 for v in all_stats),
        'independent_stream_variances_add':abs(variance-sum(v[2] for v in all_stats))<1e-12,
        'finite_population_plus_fresh_noise_identity':abs(variance-sum(exact_parts))<1e-12,
        'robust_trace_variance_bound':variance<=sum(upper_parts)+1e-12,
        'each_stream_identity':all(abs(a[2]-b)<1e-12 for a,b in zip(all_stats,exact_parts)),
    }
    assertions={k:bool(v) for k,v in assertions.items()}
    if not all(assertions.values()):raise AssertionError(assertions)
    return {'kind':'exhaustive independent finite calculation','joint_states':len(joint),
            'source_noise_independent_within_case':True,'separate_index_samples_independent':True,
            'counts':counts,'signed_powers':lam.tolist(),'target':target.tolist(),
            'enumerated_mean':mean.tolist(),'enumerated_variance':variance,
            'analytic_exact_variance':float(sum(exact_parts)),
            'certified_upper_variance':float(sum(upper_parts)),
            'assertions':assertions,'all_pass':all(assertions.values())}


def verify_allocation_and_retention():
    from certified_core import (allocate_counts, make_world, CorrectionCache,
        PaidEvidenceStore, execute_policy)
    from run_certified_study import defaults
    M=np.array([4,5,6]);p=np.array([.2,.3,.5]);meanx2=np.array([.9,1.1,.8])
    costs=np.array([1.,3.,2.]);a=p*p*meanx2*M/(M-1);b=p*p*meanx2/(M-1)
    target=.04
    n,v,cost=allocate_counts(a,b,costs,M,target)
    feasible=[]
    for counts in itertools.product(*(range(1,int(m)+1) for m in M)):
        q=np.array(counts)
        if np.sum(a/q-b)<=target+1e-14:
            feasible.append((float(q@costs),counts))
    integer_best=min(feasible)
    checks={'heterogeneous_caps_respected':bool(np.all(n<=M)),
        'allocated_variance_within_target':v<=target+1e-12,
        'rounding_cost_within_one_count_per_stream_of_exact_integer_optimum':
            bool(cost<=integer_best[0]+costs.sum()+1e-12)}
    cfg=defaults();X,p,menu,labels,truths,metadata=make_world(7101,cfg)
    C=np.eye(menu.K);cache=CorrectionCache(menu,C)
    store=PaidEvidenceStore(menu,X,labels,truths[0],seed=7101)
    first=execute_policy(store,p,C,cache,'gold',.2,cfg,7101,None)
    store.advance_epoch(truths[1],epoch=1)
    second=execute_policy(store,p,C,cache,'gold',.2,cfg,7101,first)
    resources=store.resources()
    for target_key,source_key in [('gold_count_total','new_gold_labels'),
        ('tool_count_total','fresh_tool_calls'),('gold_cost_total','gold_cost'),
        ('tool_cost_total','tool_cost'),('total_cost','total_cost')]:
        checks['retained_'+target_key+'_complete']=second[target_key]==resources[source_key]
    checks['retained_incremental_spend_zero']=second['incremental_cost']==0
    checks['retained_incremental_payload_zero']=second['logical_payload_bytes']==0
    checks['retained_moment_unchanged']=first['moment']==second['moment']
    checks['retained_cap_recorded']=second['cumulative_cap']==.5*metadata['gold_census_tariff']
    checks['globally_allocated_gold_executes']=first['success'] and second['action']=='retain'
    if not all(checks.values()):raise AssertionError(checks)
    return {'heterogeneous_cap_example':{'caps':M.tolist(),'counts':n.tolist(),
        'variance':v,'target':target,'cost':cost,'exact_integer_best_cost':integer_best[0]},
        'old_development_seed':7101,'gold_counts_first_epoch':[r['n'] for r in first['local_plans']],
        'gold_cost_first_epoch':first['total_cost'],'retained_epoch_counts':resources,
        'assertions':{k:bool(v) for k,v in checks.items()},'all_pass':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();record={'exact_variance':verify(),
        'global_gold_and_retention':verify_allocation_and_retention()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
