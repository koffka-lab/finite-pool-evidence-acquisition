"""Frozen corrected-label moments with a separate exact-H(W) certificate.

This is not Eq31's sampled-gradient h envelope. For each independent source stream,
the bound keeps finite-population variance of conditional means and fresh within-
case tool variance separate. A noisy full census retains the latter term. Only
trusted deterministic census has exactly zero acquisition variance.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
import time
from typing import Any
import numpy as np
from stochastic_evidence import readonly


@dataclass(frozen=True)
class Correction:
    source: int
    hypothesis: int
    Z: np.ndarray
    column_mass_residual: float
    max_column_norm: float

    @property
    def matrix(self): return self.Z
    def as_dict(self):
        return {'source': self.source, 'hypothesis': self.hypothesis, 'Z': self.Z.tolist(),
                'column_mass_residual': self.column_mass_residual,
                'max_column_norm': self.max_column_norm}


def gold_correction(C):
    C = np.asarray(C, float)
    return Correction(-1, -1, readonly(C), float(np.max(np.abs(C.sum(axis=0)-1))),
                      float(np.linalg.norm(C, axis=0).max()))


def make_correction_bank(menu, C, Rmax=4.):
    """Predeclared nominal inverses/projections; no hidden kernel is read.

    bank[i][a][h] is the correction for public nominal tuple h. bank[i][-1][0]
    is direct gold. A low-rank family source produces a projection for a fine task;
    its nonzero task defect is explicitly recomputed by freeze_moment_plan().
    """
    C = np.asarray(C, float)
    if C.ndim != 2 or C.shape[1] != menu.K or not np.all((C==0)|(C==1)) or not np.all(C.sum(axis=0)==1):
        raise ValueError('Invalid hard fixed ontology')
    bank = []
    for i in range(menu.n_clients):
        local = {-1: (gold_correction(C),)}
        for a in range(menu.n_sources):
            corrections = []
            for h in range(menu.n_hypotheses):
                D = C @ np.linalg.pinv(menu.kernels[i][h][a])
                # Explicitly restore the affine column-mass constraint; all bounds
                # below use this actual repaired operator, not its nominal inverse.
                D += (1-D.sum(axis=0))[None, :]/len(C)
                norm = float(np.linalg.norm(D, axis=0).max())
                if norm > Rmax + 1e-12: raise ValueError('Predeclared correction exceeds Rmax; do not silently clip')
                corrections.append(Correction(a, h, readonly(D),
                    float(np.max(np.abs(D.sum(axis=0)-1))), norm))
            local[a] = tuple(corrections)
        bank.append(local)
    return tuple(bank)


def posterior_average_correction(corrections, posterior):
    """Planning/point-estimation choice only; certify against the full confidence set."""
    posterior = np.asarray(posterior, float)
    if len(corrections) != len(posterior) or np.any(posterior < 0) or not np.isclose(posterior.sum(),1):
        raise ValueError('Invalid decoder mixture')
    if len({c.source for c in corrections}) != 1: raise ValueError('Mix only one source alphabet')
    D = sum(float(w)*c.Z for w,c in zip(posterior, corrections))
    return Correction(corrections[0].source, -2, readonly(D),
                      float(np.max(np.abs(D.sum(axis=0)-1))),
                      float(np.linalg.norm(D, axis=0).max()))


@dataclass(frozen=True)
class FrozenMomentPlan:
    menu: Any
    X_by_client: tuple
    C: np.ndarray
    p: np.ndarray
    known_by_client: tuple
    record: dict

    def as_dict(self): return self.record


def _normalise_choices(choices, counts):
    if isinstance(choices, Correction): choices = [choices]
    if np.isscalar(counts): counts = [counts]
    if len(choices) != len(counts): raise ValueError('One frozen count per source component required')
    values = []
    for choice, n in zip(choices, counts):
        if isinstance(choice, Correction):
            correction, mass = choice, 1/len(choices)
        else:
            correction, mass = choice['correction'], float(choice.get('mass', 1/len(choices)))
        if not isinstance(correction, Correction) or not math.isfinite(mass) or mass < 0 or int(n)!=n or n<0:
            raise ValueError('Invalid correction/mass/integer count')
        values.append((correction, mass, int(n)))
    if not values or abs(sum(q for _c,q,_n in values)-1)>1e-12:
        raise ValueError('Source masses must sum to one for every remaining client')
    sources = [c.source for c,q,n in values if q>0]
    if len(sources) != len(set(sources)):
        raise ValueError('Combine same-source corrections before one source stream')
    return values


def freeze_moment_plan(menu, X_by_client, p, C, known_by_client, supports,
                      choices, counts, *, delta_M=.05, delta_Q=None,
                      target_epsilon=None, remaining_budget=None, epoch=0,
                      Rmax=4., numerical_guard=1e-12):
    """Freeze BEFORE source indices/outcomes; valid for paid-history-based choices.

    choices[i] may be one Correction, or a list of Corrections / dictionaries with
    {'correction': Correction, 'mass': q}. counts[i] has matching integer counts.
    delta_M applies to this fresh estimate, not to each of its future reuses.
    """
    c0,w0 = time.process_time(),time.perf_counter()
    C = readonly(np.asarray(C,float)); weights = readonly(np.asarray(p,float))
    X = tuple(readonly(np.asarray(x,float)) for x in X_by_client)
    I = menu.n_clients
    if len(X)!=I or any(x.ndim!=2 or not len(x) or not np.isfinite(x).all() for x in X):
        raise ValueError('Every original client must remain in the feature pool')
    if len({x.shape[1] for x in X}) != 1 or C.ndim!=2 or C.shape[1]!=menu.K or not np.all((C==0)|(C==1)) or not np.all(C.sum(axis=0)==1):
        raise ValueError('Invalid common features or ontology')
    if weights.shape!=(I,) or np.any(weights<=0) or not np.isclose(weights.sum(),1,atol=1e-12,rtol=0):
        raise ValueError('Use the original positive client weights, without renormalization')
    if not 0<delta_M<1 or (delta_Q is not None and not 0<delta_Q<1): raise ValueError('Invalid failure probability')
    if any(len(v)!=I for v in (known_by_client,supports,choices,counts)):
        raise ValueError('Client arrays must include every original client')
    known = tuple({int(j):int(k) for j,k in bank.items()} for bank in known_by_client)
    clients=[]; b=V=price=0.
    for i in range(I):
        N=len(X[i]); bank=known[i]
        if any(j<0 or j>=N or k<0 or k>=menu.K for j,k in bank.items()): raise ValueError('Invalid retained gold')
        remaining=np.asarray([j for j in range(N) if j not in bank],int)
        M=len(remaining); alpha=M/N
        norms=np.linalg.norm(X[i][remaining],axis=1)
        B=float(norms.max()) if M else 0.; mean_x2=float(np.mean(norms**2)) if M else 0.
        support=tuple(int(h) for h in supports[i])
        if len(set(support))!=len(support) or any(h<0 or h>=menu.n_hypotheses for h in support): raise ValueError('Invalid confidence support')
        local={'client':i,'p':float(weights[i]),'N':N,'M':M,'alpha':alpha,
               'known_ids':sorted(bank),'known_labels':[bank[j] for j in sorted(bank)],
               'remaining_ids':remaining.tolist(),'B':B,'mean_feature_squared_norm':mean_x2,
               'confidence_support':list(support),'sources':[]}
        if not M:
            local.update(beta=0.,bias_contribution=0.,variance_contribution=0.,price=0.)
            clients.append(local); continue
        components=_normalise_choices(choices[i],counts[i])
        if not support and any(c.source!=-1 and q>0 for c,q,n in components):
            raise ValueError('Empty confidence support requires a direct-gold alternative; never a vacuous correction')
        evaluated_support=support or (0,)
        corrected={h:np.zeros_like(C) for h in evaluated_support}
        local_V=local_price=0.
        for correction,q,n in components:
            if correction.source < -1 or correction.source>=menu.n_sources: raise ValueError('Invalid source')
            if n>M or (q>0 and n<1) or (q==0 and n!=0): raise ValueError('Positive-mass source needs1<=n<=M; zero mass incurs no count')
            if q==0: continue
            D=np.asarray(correction.Z,float); Z=q*D; a=correction.source
            outputs=menu.K if a==-1 else menu.kernels[i][0][a].shape[0]
            if D.shape!=(len(C),outputs) or not np.isfinite(D).all() or np.linalg.norm(D,axis=0).max()>Rmax+1e-10:
                raise ValueError('Invalid bounded correction')
            if np.max(np.abs(D.sum(axis=0)-1))>1e-10: raise ValueError('Correction violates affine column mass')
            if a==-1 and not np.array_equal(D,C): raise ValueError('Direct gold must use the exact task map')
            means_bound=within_bound=0.
            column_squares=np.sum(Z*Z,axis=0)
            for h in evaluated_support:
                Q=np.eye(menu.K) if a==-1 else menu.kernels[i][h][a]
                mu=Z@Q; mu2=np.sum(mu*mu,axis=0)
                within=column_squares@Q-mu2
                corrected[h]+=mu
                means_bound=max(means_bound,float(mu2.max()))
                within_bound=max(within_bound,float(np.maximum(within,0).max()))
            if a==-1: within_bound=0.
            else:
                means_bound+=numerical_guard;within_bound+=numerical_guard
            fpc=(M-n)/(n*(M-1)) if M>1 else 0.
            component_V=(float(weights[i])*alpha)**2*mean_x2*(fpc*means_bound+within_bound/n)
            unit=float(menu.gold_prices[i] if a==-1 else menu.prices[i,a])
            local_V+=component_V;local_price+=n*unit
            local['sources'].append({'source':a,'nominal_hypothesis':correction.hypothesis,
                'mass':q,'count':n,'Z':Z.tolist(),'unit_price':unit,'price':n*unit,
                'max_column_norm':float(np.linalg.norm(Z,axis=0).max()),
                'between_mean_envelope':means_bound,'within_noise_envelope':within_bound,
                'finite_population_factor':fpc,'variance_contribution':component_V})
        beta=max(float(np.linalg.norm(value-C,axis=0).max()) for value in corrected.values())
        if any(c.source!=-1 and q>0 for c,q,n in components): beta+=numerical_guard
        local_b=float(weights[i])*alpha*B*beta
        local.update(beta=beta,bias_contribution=local_b,variance_contribution=local_V,price=local_price)
        b+=local_b;V+=local_V;price+=local_price;clients.append(local)
    if remaining_budget is not None and price>float(remaining_budget)+1e-9:
        raise ValueError('Frozen integer production plan exceeds remaining paid budget')
    radius=b+math.sqrt(V/delta_M);mse=b*b+V
    h=hashlib.sha256()
    for x in X:h.update(str(x.shape).encode());h.update(x.tobytes())
    h.update(C.tobytes());h.update(weights.tobytes())
    record={'menu_sha256':menu.sha256,'fixed_objective_sha256':h.hexdigest(),'epoch':int(epoch),
            'C':C.tolist(),'p':weights.tolist(),'clients':clients,'production_price':price,
            'bias_bound':b,'variance_bound':V,'mse_bound_on_valid_confidence':mse,
            'radius':radius,'delta_M':float(delta_M),'delta_Q':delta_Q,
            'failure_probability_union_bound':None if delta_Q is None else float(delta_M+delta_Q),
            'target_epsilon':target_epsilon,
            'target_mse_attained':None if target_epsilon is None else mse<=float(target_epsilon)**2,
            'target_radius_attained':None if target_epsilon is None else radius<=float(target_epsilon),
            'certificate_kind':'corrected_label_moment_exact_H_finite_pool_plus_fresh_noise',
            'source_index_streams':'independent_uniform_without_replacement',
            'noisy_census_has_remaining_tool_variance':True,
            'cache_reuse_does_not_tighten_bound_or_spend_new_failure_probability':True,
            'numerical_guard':numerical_guard,'Rmax':Rmax}
    serialized=json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    record['serialized_plan_bytes']=len(serialized)
    record['build_cpu_seconds']=time.process_time()-c0;record['build_wall_seconds']=time.perf_counter()-w0
    return FrozenMomentPlan(menu,X,C,weights,known,record)


def acquire_moment(store, plan, *, index_seed):
    """Acquire frozen independent source streams; retain terminal gold afterward."""
    c0,w0=time.process_time(),time.perf_counter()
    if store.menu.sha256!=plan.menu.sha256 or store.epoch!=plan.record['epoch']:
        raise ValueError('Plan belongs to a different menu or stationary epoch')
    if any(store.known(i)!=bank for i,bank in enumerate(plan.known_by_client)):
        raise ValueError('Paid bank changed after freezing; rebuild before sampling')
    start=len(store.ledger);before=store.resources()
    local_moments=[];known_parts=[];remaining_parts=[];streams=[]
    for i,client in enumerate(plan.record['clients']):
        X=plan.X_by_client[i];N=client['N'];bank=plan.known_by_client[i]
        ids=np.asarray(sorted(bank),int);labels=np.asarray([bank[j] for j in ids],int)
        exact=(plan.C[:,labels]@X[ids]/N) if len(ids) else np.zeros((len(plan.C),X.shape[1]))
        remaining=np.zeros_like(exact);U=np.asarray(client['remaining_ids'],int)
        for component in client['sources']:
            a=component['source'];n=component['count']
            rng=np.random.default_rng(np.random.SeedSequence([int(index_seed),i,a+1,23093]))
            sample=rng.choice(U,n,replace=False)
            if a==-1:
                outcome=store.gold(i,sample,phase='terminal_production',retain=False)
                calls=[]
            else:
                batch=store.tools(i,sample,a,phase='terminal_production')
                outcome=batch.outcomes;calls=list(batch.call_ids)
            Z=np.asarray(component['Z'],float)
            part=client['alpha']*(Z[:,outcome]@X[sample])/n
            remaining+=part
            streams.append({'client':i,'source':a,'count':n,'ids':sample.tolist(),
                            'outcomes':outcome.tolist(),'call_ids':calls,
                            'remaining_contribution':part.tolist()})
        known_parts.append(exact);remaining_parts.append(remaining);local_moments.append(exact+remaining)
    moment=sum(plan.p[i]*value for i,value in enumerate(local_moments))
    # No new production gold was inserted into the exact term above.
    store.retain_pending()
    after=store.resources();price=after['total_cost']-before['total_cost']
    if not math.isclose(price,plan.record['production_price'],rel_tol=1e-12,abs_tol=1e-9):
        raise ArithmeticError('Actual source charges differ from the frozen count plan')
    record={'label_moment':moment.tolist(),'local_label_moments':[a.tolist() for a in local_moments],
            'exact_retained_contributions':[a.tolist() for a in known_parts],
            'estimated_remaining_contributions':[a.tolist() for a in remaining_parts],
            'streams':streams,'index_seed':int(index_seed),'plan':plan.record,
            'bias_bound':plan.record['bias_bound'],'variance_bound':plan.record['variance_bound'],
            'mse_bound':plan.record['mse_bound_on_valid_confidence'],'radius':plan.record['radius'],
            'certificate':{'valid_given_confidence_and_sampling':True,
                'failure_probability_union_bound':plan.record['failure_probability_union_bound'],
                'fixed_objective_sha256':plan.record['fixed_objective_sha256'],
                'pointwise_for_all_W':True,'reuse_does_not_create_independent_estimates':True,
                'label_target_and_features_must_remain_fixed':True,
                'later_channel_drift_alone_does_not_invalidate_old_moment':True},
            'production_cost':price,'total_cost':after['total_cost'],
            'ledger':store.ledger[start:],
            'query_cpu_seconds':after['query_cpu_seconds']-before['query_cpu_seconds'],
            'query_wall_seconds':after['query_wall_seconds']-before['query_wall_seconds'],
            'query_serialized_bytes':after['serialized_bytes']-before['serialized_bytes']}
    payload=json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    record['serialized_estimate_bytes']=len(payload)
    record['acquisition_cpu_seconds']=time.process_time()-c0;record['acquisition_wall_seconds']=time.perf_counter()-w0
    record['controller_cpu_seconds']=record['acquisition_cpu_seconds']-record['query_cpu_seconds']
    record['controller_wall_seconds']=record['acquisition_wall_seconds']-record['query_wall_seconds']
    return record
