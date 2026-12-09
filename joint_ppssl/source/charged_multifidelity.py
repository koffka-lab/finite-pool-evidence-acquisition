"""Charged PP-SSL and fixed-power PPI controls for the finite-pool experiment.

The gradient and lambda updates follow Shoham et al., NeurIPS 2025, Eqs.6,12.
This is an explicitly disclosed finite-paid-bank/full-batch adaptation. A common
constant model step replaces the paper's AdaGrad model step; no fresh-batch
convergence theorem or confidence guarantee is asserted for reused bank data.
All teacher calibration, labeled-bank and teacher-only calls are purchased.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from federated_learning import probabilities
from stochastic_calibration import FiniteCalibration


@dataclass
class PPClientBank:
    p: float
    n_total: int
    X_pilot: np.ndarray
    T_pilot: np.ndarray
    X_labeled: np.ndarray
    T_labeled: np.ndarray
    F_labeled: np.ndarray
    X_unlabeled: np.ndarray
    F_unlabeled: np.ndarray
    decoder: np.ndarray
    ids_pilot: np.ndarray
    ids_labeled: np.ndarray
    ids_unlabeled: np.ndarray
    target_ids: np.ndarray

    @property
    def alpha(self): return len(self.target_ids)/self.n_total


@dataclass
class ChargedPPBank:
    clients: tuple
    C: np.ndarray
    record: dict
    resources: dict


def _teacher_decoder(menu, cal, i, a, labels, C):
    """Paid-pilot posterior predictive teacher, frozen before production."""
    posterior = cal.posterior(i)
    q = sum(float(w)*menu.kernels[i][h][a] for h,w in enumerate(posterior))
    prevalence = np.bincount(np.asarray(labels,int),minlength=menu.K).astype(float)+.5
    prevalence /= prevalence.sum()
    joint = q*prevalence[None,:]
    denom = joint.sum(axis=1)
    fine = np.divide(joint.T,denom[None,:],out=np.full((menu.K,len(denom)),1/menu.K),where=denom[None,:]>0)
    return C@fine


def acquire_prediction_powered(store, public, C, *, seed,
        budget_fraction=None, budgets=None, source=1, pilot_n=8,
        unlabeled_ratio=4., delta_Q=.01):
    """Acquire disjoint uniform banks after an independently charged pilot.

    The original client pool is decomposed into exact paid-pilot contribution
    and an alpha-weighted estimator of its complement. Later labeled-bank gold
    remains purchased/retained but is not double-counted in that decomposition.
    Budgets are local hard acquisition caps, including the pilot. Existing paid
    prefixes are rejected because this baseline's target decomposition is frozen
    from an empty bank; no free pretraining/calibration is admitted.
    """
    t0,w0=time.process_time(),time.perf_counter()
    C=np.asarray(C,float); m=store.menu.n_clients
    if C.ndim!=2 or C.shape[1]!=store.menu.K or not np.allclose(C.sum(0),1):
        raise ValueError('Invalid fixed ontology')
    if len(public.train)!=m or any(store.known(i) for i in range(m)) or store.total_cost!=0:
        raise ValueError('Requires matching public clients and an empty paid store')
    sources=np.full(m,int(source),int) if np.isscalar(source) else np.asarray(source,int)
    if sources.shape!=(m,) or np.any(sources<0) or np.any(sources>=store.menu.n_sources):
        raise ValueError('Invalid teacher source')
    if pilot_n<0 or int(pilot_n)!=pilot_n or unlabeled_ratio<0:
        raise ValueError('Invalid acquisition tuning')
    if budgets is None:
        if budget_fraction is None or not 0<budget_fraction<=1:
            raise ValueError('Provide positive whole-run budget fraction or local budgets')
        budgets=np.array([float(budget_fraction)*len(x)*g for x,g in zip(public.train,store.menu.gold_prices)])
    budgets=np.asarray(budgets,float)
    if budgets.shape!=(m,) or np.any(budgets<0): raise ValueError('Invalid local budgets')
    cal=FiniteCalibration(store.menu,delta_Q=delta_Q,max_epochs=1)
    banks=[]; rows=[]
    for i,(X,p,B,a) in enumerate(zip(public.train,public.weights,budgets,sources)):
        n=len(X); g=float(store.menu.gold_prices[i]); c=float(store.menu.prices[i,a])
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),i,43157]))
        order=rng.permutation(n)
        # Reserve enough for at least one labeled-bank case where affordable.
        n_p=min(int(pilot_n),max(0,n-1),max(0,int(np.floor((B-g)/(g+c)))))
        pilot_ids=order[:n_p]
        receipts=store.audit_many(i,pilot_ids,int(a)) if n_p else ()
        for receipt in receipts: cal.update(receipt)
        pilot_y=np.array([r.label for r in receipts],int)
        decoder=_teacher_decoder(store.menu,cal,i,int(a),pilot_y,C)
        remaining=order[n_p:]
        left=float(B-n_p*(g+c)); nr=len(remaining)
        n_l=min(nr,int(np.floor(left/(g+c*(1+unlabeled_ratio))))) if nr else 0
        n_u=min(max(0,nr-n_l),max(0,int(np.floor((left-n_l*(g+c))/c)))) if n_l else 0
        if n_l+n_u==nr and n_u>1:
            # Once every remaining case already has a planned teacher call,
            # spare budget can move uniform-prefix cases into the labeled bank.
            extra=min(n_u-1,max(0,int(np.floor((left-n_l*(g+c)-n_u*c)/g))))
            n_l+=extra;n_u-=extra
        # If a pseudo-label bank cannot be afforded, buy a useful gold-only bank.
        fallback=not(n_l>=1 and n_u>=1)
        if fallback:
            n_l=min(nr,max(0,int(np.floor(left/g)))); n_u=0
        lids=remaining[:n_l]; uids=remaining[n_l:n_l+n_u]
        ly=store.gold(i,lids,phase='pp_ssl_labeled_bank') if n_l else np.empty(0,int)
        if not fallback:
            lu=store.tools(i,lids,int(a),phase='pp_ssl_labeled_teacher').outcomes
            uu=store.tools(i,uids,int(a),phase='pp_ssl_unlabeled_teacher').outcomes
            fl=decoder[:,lu].T; fu=decoder[:,uu].T
        else:
            fl=np.zeros((n_l,C.shape[0]));fu=np.zeros((0,C.shape[0]))
        spent=sum(r['price'] for r in store.ledger if r.get('client')==i)
        if spent>B+1e-8: raise ArithmeticError('Baseline exceeded local hard budget')
        bank=PPClientBank(float(p),n,X[pilot_ids],C[:,pilot_y].T,X[lids],C[:,ly].T,
                          fl,X[uids],fu,decoder,pilot_ids,lids,uids,remaining)
        banks.append(bank)
        rows.append({'client':i,'budget':float(B),'cost':float(spent),'source':int(a),
                     'pilot_count':int(n_p),'labeled_count':int(n_l),'unlabeled_count':int(n_u),
                     'gold_only_fallback':bool(fallback),'pilot_ids':pilot_ids.tolist(),
                     'labeled_ids':lids.tolist(),'unlabeled_ids':uids.tolist(),
                     'teacher_decoder':decoder.tolist(),'alpha':float(bank.alpha),
                     'original_client_weight':float(p),'original_pool_size':n})
    resources=store.resources()
    resources.update({'acquisition_cpu_seconds':time.process_time()-t0,
                      'acquisition_wall_seconds':time.perf_counter()-w0})
    record={'method':'charged_finite_pool_PP_SSL_bank',
            'reference':'Shoham et al., NeurIPS 2025, gradient Eq6 and power update Eq12',
            'source_url':'https://proceedings.neurips.cc/paper_files/paper/2025/file/9cc0e5d8a29b755ef6e52a3b5322feb5-Paper-Conference.pdf',
            'adaptations':['fixed paid banks reused over 75 rounds','common constant model step',
                           'original p_i and exact paid-pilot decomposition',
                           'teacher calibrated from separately charged pilot'],
            'coverage_claim':False,'fresh_batch_unbiased_training_theorem_claim':False,
            'budgets':budgets.tolist(),'pilot_n_setting':int(pilot_n),
            'unlabeled_ratio_setting':float(unlabeled_ratio),'clients':rows,
            'calibration':cal.record()}
    return ChargedPPBank(tuple(banks),C,record,resources)


def _sample_gradient(W,X,T):
    if not len(X): return np.zeros_like(W)
    return (probabilities(W,X)-T).T@X/len(X)


def pp_components(W,bank, *, public=None,exact_public_H=False):
    """Return g_gold and d_teacher such that Eq6 is g_gold + lambda*d."""
    g=np.zeros_like(W);d=np.zeros_like(W)
    for b in bank.clients:
        if len(b.X_pilot):
            g+=b.p*len(b.X_pilot)/b.n_total*_sample_gradient(W,b.X_pilot,b.T_pilot)
        if b.alpha and len(b.X_labeled):
            g+=b.p*b.alpha*_sample_gradient(W,b.X_labeled,b.T_labeled)
            if len(b.X_unlabeled):
                d+=b.p*b.alpha*(_sample_gradient(W,b.X_unlabeled,b.F_unlabeled)
                               -_sample_gradient(W,b.X_labeled,b.F_labeled))
    if exact_public_H:
        if public is None: raise ValueError('Exact public H needs the common public feature pool')
        H=sum(p*probabilities(W,X).T@X/len(X) for p,X in zip(public.weights,public.train))
        M=np.zeros_like(W);D=np.zeros_like(W)
        for b in bank.clients:
            if len(b.X_pilot):M+=b.p/b.n_total*b.T_pilot.T@b.X_pilot
            if b.alpha and len(b.X_labeled):
                M+=b.p*b.alpha*b.T_labeled.T@b.X_labeled/len(b.X_labeled)
                if len(b.X_unlabeled):
                    D+=b.p*b.alpha*(b.F_unlabeled.T@b.X_unlabeled/len(b.X_unlabeled)
                                   -b.F_labeled.T@b.X_labeled/len(b.X_labeled))
        g=H-M;d=-D
    return g,d


def ppi_fixed_power(bank, *, initial_W=None, exact_public_H=False):
    """Clipped scalar covariance plug-in; empirical adaptation, not MultiPPI."""
    r=bank.C.shape[0];dim=bank.clients[0].X_pilot.shape[1]
    W=np.zeros((r,dim)) if initial_W is None else np.asarray(initial_W,float)
    numer=denom=0.
    for b in bank.clients:
        nl,nu=len(b.X_labeled),len(b.X_unlabeled)
        if nl<2 or nu<2:continue
        if exact_public_H:
            gl=-b.T_labeled[:,:,None]*b.X_labeled[:,None,:]
            fl=-b.F_labeled[:,:,None]*b.X_labeled[:,None,:]
            fu=-b.F_unlabeled[:,:,None]*b.X_unlabeled[:,None,:]
        else:
            prl=probabilities(W,b.X_labeled);pru=probabilities(W,b.X_unlabeled)
            gl=(prl-b.T_labeled)[:,:,None]*b.X_labeled[:,None,:]
            fl=(prl-b.F_labeled)[:,:,None]*b.X_labeled[:,None,:]
            fu=(pru-b.F_unlabeled)[:,:,None]*b.X_unlabeled[:,None,:]
        gc=gl-gl.mean(0);fc=fl-fl.mean(0);uc=fu-fu.mean(0)
        weight=(b.p*b.alpha)**2
        numer+=weight*float(np.sum(gc*fc))/(nl-1)/nl
        denom+=weight*(float(np.sum(fc**2))/(nl-1)/nl+float(np.sum(uc**2))/(nu-1)/nu)
    lam=float(np.clip(numer/denom,0,1)) if denom>0 else 0.
    return lam,{'covariance_numerator':float(numer),'variance_denominator':float(denom),
                'lambda':lam,'scope':'same-bank empirical scalar PPI++-style power estimate'}


def train_prediction_powered(public,bank, *, rounds=75,step=2.,online=True,
        initial_lambda=1.,fixed_lambda=None,exact_public_H=False,initial_W=None):
    """Eq6 and Eq12; returns the same (W, checkpoints, resources) as root trainer."""
    t0,w0=time.process_time(),time.perf_counter()
    W=np.zeros((bank.C.shape[0],public.train[0].shape[1])) if initial_W is None else np.asarray(initial_W,float).copy()
    if fixed_lambda is None and not online:
        lam,power_info=ppi_fixed_power(bank,initial_W=W,exact_public_H=exact_public_H)
    else:
        lam=float(initial_lambda if fixed_lambda is None else fixed_lambda);power_info={}
    if not 0<=lam<=1:raise ValueError('Power must belong to [0,1]')
    sumsq=0.;history=[];checkpoints={0:W.copy()}
    for t in range(1,int(rounds)+1):
        g,d=pp_components(W,bank,public=public,exact_public_H=exact_public_H)
        combined=g+lam*d
        used=lam
        W-=float(step)*combined
        derivative=2*float(np.sum(combined*d))
        if online:
            sumsq+=derivative**2
            if sumsq>0:lam=float(np.clip(lam-derivative/np.sqrt(2*sumsq),0,1))
        history.append({'round':t,'lambda_used':used,'lambda_next':lam,
                        'power_derivative':derivative,'gradient_norm':float(np.linalg.norm(combined))})
        if not np.isfinite(W).all():raise FloatingPointError('Nonfinite PP-SSL model')
        if t in (1,5,10,24,25,49,50,75) or t==rounds:checkpoints[t]=W.copy()
    resources={'training_cpu_seconds':time.process_time()-t0,'training_wall_seconds':time.perf_counter()-w0,
               'rounds':int(rounds),'step_size':float(step),'online_power':bool(online),
               'exact_public_H_adaptation':bool(exact_public_H),'power_initial_estimate':power_info,
               'power_history':history,'last_lambda':float(lam),
               'communication_bytes':int(rounds*(2*len(public.train)+1)*W.size*8),
               'communication_model':'two float64 client gradient components plus common W; simulated bytes',
               'coverage_claim':False,'fresh_batch_convergence_theorem_claim':False}
    return W,checkpoints,resources
