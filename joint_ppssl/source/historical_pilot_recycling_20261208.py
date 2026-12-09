"""Bias-qualified recycling of a uniform pilot into a calibrated paired bank.

The only non-public inputs are already purchased labels and source outcomes.
This module neither acquires evidence nor receives evaluator labels. The
original correction-bias qualification is retained; no control-variate
orthogonality or adaptive-iterate unbiasedness is asserted.
"""
from __future__ import annotations
import time
import numpy as np
from pilot_recycling_replay import _pack, public_gamma
from paired_gradient_replay import build_paired_bank
from pilot_recycling_replay import OnlineOperator
from pilot_recycling_stable_replay import build_online_reference
from federated_learning import probabilities


def build_historical_recycled(public, paid, *, multiplier, candidate_cap):
    start_c, start_w = time.process_time(), time.perf_counter()
    base = build_paired_bank(public, paid)
    acq = paid['acquisition']
    if not acq.get('pilot'):
        raise ValueError('A separately paid initial uniform pilot is required')
    moment = acq['moment']; plan = moment['plan']; C = np.asarray(plan['C'], float)
    streams = {(int(s['client']), int(s['source'])): s for s in moment['streams']}
    weights, targets, details = [], [], []
    expected = np.zeros_like(base.moment)
    for i, (X, local) in enumerate(zip(public.train, plan['clients'])):
        p, N, alpha = float(local['p']), int(local['N']), float(local['alpha'])
        pilot = np.asarray(acq['pilot']['all_paid_pilot_ids'][i], int)
        events = [e for e in paid['ledger'] if e.get('operation') == 'gold'
                  and e.get('phase') == 'residual_uniform_pilot' and e.get('client') == i]
        if (len(events) != 1 or len(pilot) != 16 or len(set(pilot)) != 16
                or events[0]['ids'] != pilot.tolist() or events[0]['new_ids'] != pilot.tolist()):
            raise ValueError('Initial uniform16 pilot is not authenticated')
        A = np.asarray(local['known_ids'], int); yA = np.asarray(local['known_labels'], int)
        lookup = dict(zip(A.tolist(), yA.tolist()))
        if (not set(pilot) <= set(lookup)
                or events[0]['labels'] != [lookup[int(j)] for j in pilot]):
            raise ValueError('Unpaid or later-adaptive label entered the pilot')
        w = np.zeros(N); target = np.zeros((N, len(C)))
        w[A] += p / N; target[A] += p / N * C[:, yA].T
        for s in local['sources']:
            if not s['mass']: continue
            obs = streams[i, int(s['source'])]
            ids, outcomes = np.asarray(obs['ids'], int), np.asarray(obs['outcomes'], int)
            Z = np.asarray(s['Z'], float)
            w[ids] += p * alpha * float(s['mass']) / len(ids)
            target[ids] += p * alpha / len(ids) * Z[:, outcomes].T
        gamma, public_base, nominal = public_gamma(N, len(pilot), candidate_cap, multiplier)
        pilot_T = C[:, np.asarray(events[0]['labels'], int)].T
        expected += (1 - gamma) * (target.T @ X) + gamma * p / len(pilot) * pilot_T.T @ X[pilot]
        w *= 1 - gamma; target *= 1 - gamma
        w[pilot] += gamma * p / len(pilot)
        target[pilot] += gamma * p / len(pilot) * pilot_T
        weights.append(w); targets.append(target)
        details.append({'client': i, 'original_N': N, 'original_p': p,
                        'initial_pilot_ids': pilot.tolist(), 'pilot_size': len(pilot),
                        'gamma': gamma, 'gamma_pool_public_reference': public_base,
                        'nominal_gold_equivalent_count': nominal,
                        'multiplier': float(multiplier), 'frozen_A_count': len(A)})
    op = _pack(public, C, weights, targets, details, public_L=base.public_L,
        scope='Fixed-W unconditional bias equals (1-gamma) times the original conditional correction bias averaged over paid history; no orthogonality or exact-unbiased claim')
    if np.max(np.abs(op.moment - expected)) > 1e-11:
        raise ArithmeticError('Pilot mixture affine moment changed')
    if multiplier == 0 and (np.max(np.abs(op.moment-base.moment)) > 1e-11
                            or abs(op.sample_L-base.sample_L) > 1e-12):
        raise ArithmeticError('Zero recycling did not recover the calibrated bank')
    op.record.update(parent_operator='bias_qualified_historical_calibrated_paired',
        multiplier=float(multiplier), candidate_cap=float(candidate_cap),
        inherited_original_bias_bound=float(moment['bias_bound']),
        pilot_control_orthogonality_claim=False, unconditional_unbiased_claim=False,
        setup_cpu_seconds=time.process_time()-start_c,
        setup_wall_seconds=time.perf_counter()-start_w)
    return op


def build_blended_ppssl(public, paid, C, *, multiplier, cap):
    """Give the same deterministic pilot recycling to the PP-SSL comparator."""
    start_c,start_w=time.process_time(),time.perf_counter()
    original=build_online_reference(public,paid,C)
    d=original.X.shape[1];G0=np.zeros((d,d));G1=np.zeros_like(G0);clients=[];details=[]
    for i,b in enumerate(original.clients):
        A,R,S=b['A'],b['R'],b['S'];na=A.stop-A.start;nr=R.stop-R.start;ns=S.stop-S.start
        gamma,base,nominal=public_gamma(b['N'],na,cap,multiplier)
        XA,XR,XS=original.X[A],original.X[R],original.X[S]
        pilot_gram=b['p']/na*XA.T@XA
        base_pilot=b['p']/b['N']*XA.T@XA
        gold=b['p']*b['alpha']/nr*XR.T@XR if nr else np.zeros_like(G0)
        weak=b['p']*b['alpha']/ns*XS.T@XS if nr and ns else gold
        G0+=gamma*pilot_gram+(1-gamma)*(base_pilot+gold)
        G1+=gamma*pilot_gram+(1-gamma)*(base_pilot+weak)
        clients.append({**b,'gamma':gamma})
        details.append({'client':i,'pilot_size':na,'gamma':gamma,'public_base':base,'nominal_count':nominal})
    L=.5*max(float(np.linalg.eigvalsh(G0)[-1]),float(np.linalg.eigvalsh(G1)[-1]))
    if multiplier==0 and abs(L-original.sample_L)>1e-12:raise ArithmeticError('PPSSL gamma0 curvature differs')
    record={**original.record,'pilot_recycling':details,'multiplier':float(multiplier),
        'lambda0_gram':G0.tolist(),'lambda1_gram':G1.tolist(),'sampled_safe_L':L,'sample_L':L,
        'power_rule':'Derivative of squared combined gradient uses recycled d=(1-gamma)*original proxy difference',
        'step_rule':'Same safe endpoint-Gram rule, computed for each fixed pilot mixture',
        'unconditional_fixed_W_mean':'Only fixed power is covered; adaptive reused-bank powers retain original qualification',
        'setup_cpu_seconds':time.process_time()-start_c,'setup_wall_seconds':time.perf_counter()-start_w}
    return OnlineOperator(original.X,tuple(clients),original.shape,L,original.public_L,record)


def blended_ppssl_components(W,op):
    g,d=np.zeros_like(W),np.zeros_like(W)
    for b in op.clients:
        A,R,S=b['A'],b['R'],b['S'];na=A.stop-A.start;nr=R.stop-R.start;ns=S.stop-S.start
        gamma=b['gamma'];p=b['p'];scale=1-gamma
        if na:
            pa=probabilities(W,op.X[A]);local=(pa-b['T_A']).T@op.X[A]/na
            g+=(gamma*p+scale*p*na/b['N'])*local
        if b['alpha'] and nr:
            pr=probabilities(W,op.X[R]);g+=scale*p*b['alpha']*((pr-b['T_R']).T@op.X[R]/nr)
            if ns:
                ps=probabilities(W,op.X[S])
                d+=scale*p*b['alpha']*((ps-b['F_S']).T@op.X[S]/ns-(pr-b['F_R']).T@op.X[R]/nr)
    return g,d


def train_blended_ppssl(op,round_grid,*,inherited,replay_cpu_start,replay_wall_start):
    tc,tw=time.process_time(),time.perf_counter();W=np.zeros(op.shape)
    step,lam,sumsq=1/op.sample_L,1.,0.;models,records,history={},{},[];I=len(op.clients)
    for t in range(1,max(round_grid)+1):
        g,d=blended_ppssl_components(W,op);grad=g+lam*d;used=lam;W-=step*grad
        deriv=2*float(np.sum(grad*d));sumsq+=deriv**2
        if sumsq>0:lam=float(np.clip(lam-deriv/np.sqrt(2*sumsq),0.,1.))
        history.append((used,lam,deriv,sumsq))
        if not np.isfinite(W).all():raise FloatingPointError('Nonfinite matched PPSSL model')
        if t not in round_grid:continue
        payload=np.asarray(W,np.float64).tobytes(order='C');models[t]=np.frombuffer(payload,np.float64).reshape(W.shape).copy()
        final_bytes=int(t*(2*I+1)*W.size*8);total_bytes=int(inherited['logical_bytes']+op.record['logical_curvature_setup_bytes']+final_bytes)
        nowc,noww=time.process_time(),time.perf_counter()
        records[t]={'rounds':t,'step':step,'sample_L':op.sample_L,'public_L':op.public_L,
            'training_cpu_seconds':nowc-tc,'training_wall_seconds':noww-tw,
            'new_replay_process_seconds':nowc-replay_cpu_start,'new_replay_elapsed_seconds':noww-replay_wall_start,
            'complete_process_seconds':inherited['process_seconds']+nowc-replay_cpu_start,
            'complete_elapsed_seconds':inherited['elapsed_seconds']+noww-replay_wall_start,
            'complete_logical_bytes':total_bytes,'inherited_acquisition_logical_bytes':inherited['logical_bytes'],
            'curvature_setup_logical_bytes':op.record['logical_curvature_setup_bytes'],
            'final_training_logical_bytes':final_bytes,'checkpoint_delivery_in_training_clock':True,
            'output_packet_bytes':len(payload),'packet_already_in_last_broadcast':True,
            'last_used_gradient_norm':float(np.linalg.norm(grad)),'online_lambda':lam,'lambda_used_last_step':used}
    return models,records,history
