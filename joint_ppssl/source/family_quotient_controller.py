"""Separate task-quotient information addendum to the frozen family controller.

Only audit planning changes. Raw likelihoods, all confidence vertices, terminal
corrections, retained trusted labels and budget constraints are unchanged.
No-transfer uses the quotient of the source receiving that observation; fixed
production uses its allowed source. A singleton quotient reuses the original
MI expression exactly, avoiding unnecessary arithmetic and changed tie order.
Parent source SHA256: c5d0b69d25dff50b59b3baa35d3151b763a655ed6a039f518fe0ff7536c9c45d
"""
from __future__ import annotations
import time
import numpy as np
from scipy.special import logsumexp
from task_quotient_information import build_task_quotient, quotient_information


class SeparateCalibration:
    """Matched no-transfer ablation: source-specific marginal LR confidence."""
    def __init__(self,menu,delta_Q=.01,max_epochs=1):
        self.menu=menu
        self.loglik=np.zeros((menu.n_clients,menu.n_sources,menu.n_hypotheses))
        self.max_log_e=np.zeros_like(self.loglik)
        self.delta=delta_Q/(menu.n_clients*menu.n_sources*max_epochs)
        self.receipts=[]
    def update(self,r):
        if not r.fresh or not r.predictable:raise ValueError('Invalid calibration receipt')
        if r.menu_sha256!=self.menu.sha256 or r.epoch!=0:raise ValueError('Wrong dictionary/epoch')
        if (r.store_id,r.call_id) in self.receipts:raise ValueError('Duplicate calibration receipt')
        self.receipts.append((r.store_id,r.call_id))
        q=np.array([self.menu.kernels[r.client][h][r.source][r.outcome,r.label]
                    for h in range(self.menu.n_hypotheses)])
        self.loglik[r.client,r.source]+=np.log(q)
        v=self.loglik[r.client,r.source]
        self.max_log_e[r.client,r.source]=np.maximum(self.max_log_e[r.client,r.source],logsumexp(v)-np.log(len(v))-v)
    def confidence(self,i,source=1):
        logE=self.max_log_e[i,source]
        return tuple(np.flatnonzero(logE < np.log(1/self.delta)).tolist())
    def posterior(self,i,source=1):
        v=self.loglik[i,source]
        return np.exp(v-logsumexp(v))
    def record(self):
        return {'kind':'separate_source_e_process','delta_per_source':self.delta,
                'log_likelihoods':self.loglik.tolist(),'max_log_e':self.max_log_e.tolist(),
                'n_receipts':len(self.receipts)}


def confidence_for(cal,i,a):
    return cal.confidence(i,a) if isinstance(cal,SeparateCalibration) else cal.confidence(i)


def posterior_for(cal,i,a):
    return cal.posterior(i,a) if isinstance(cal,SeparateCalibration) else cal.posterior(i)


def projected_defect(menu,C,i,a,D,support):
    return max(float(np.max(np.linalg.norm(D@menu.kernels[i][h][a]-C,axis=0)))
               for h in support) if support else float('inf')


def information(menu,posterior,i,a,label):
    q=np.stack([menu.kernels[i][h][a][:,label] for h in range(menu.n_hypotheses)])
    predictive=posterior@q
    return float(np.sum(posterior[:,None]*q*np.log(q/predictive[None,:])))


def choose_audit(store,cal,i,remaining_budget,rng,allowed_sources=(0,1,2,3),quotient=None):
    """Commit to source/case before its fresh outcome; selected old anchors OK."""
    menu=store.menu;known=store.known(i);remaining=store.remaining(i)
    # A source-specific ablation uses only evidence informative about that source.
    def score(posterior,a,y):
        q=quotient[a] if isinstance(quotient,dict) else quotient
        if q is None or len(q.group_members_by_client[i])==menu.n_hypotheses:
            return information(menu,posterior,i,a,y)
        return quotient_information(menu,posterior,i,a,y,q)
    choices=[]
    anchors={}
    for j,y in sorted(known.items()):
        anchors.setdefault(y,j)
    for a in allowed_sources:
        posterior=posterior_for(cal,i,a)
        for y,j in anchors.items():
            cost=menu.prices[i,a]
            if cost<=remaining_budget+1e-9:
                gain=score(posterior,a,y)
                choices.append((gain/cost,gain,-cost,-a,-j,int(j),a,'refresh'))
        cost=menu.gold_prices[i]+menu.prices[i,a]
        if len(remaining) and cost<=remaining_budget+1e-9:
            # Auxiliary label prior uses purchased labels only; uniform initially.
            counts=np.ones(menu.K)
            for y in known.values():counts[y]+=1
            prior=counts/counts.sum()
            gain=sum(prior[y]*score(posterior,a,y) for y in range(menu.K))
            choices.append((gain/cost,gain,-cost,-a,-len(store.X_by_client[i]),None,a,'new'))
    if not choices:return None
    best=max(choices,key=lambda z:z[:5])
    j=best[5] if best[5] is not None else int(rng.choice(remaining))
    return int(j),int(best[6]),best[7],float(best[1])


def local_options(menu,C,bank,i,support_by_source,budget,remaining,N,*,criterion=True,
                  fixed_source=None,map_h=None):
    """Rank frozen single-source plans by conservative task moment MSE.

    The deployed global plan is subsequently certified by stochastic_moments;
    this separable score is allocation heuristic, not the original SOCP solver.
    """
    from stochastic_moments import gold_correction
    if remaining==0:return [(0.,gold_correction(C),0,{'bias':0.,'variance':0.})]
    alpha=remaining/N
    options=[]
    sources=range(menu.n_sources) if fixed_source is None else (fixed_source,)
    for a in sources:
        n=min(remaining,int(np.floor((budget+1e-9)/menu.prices[i,a])))
        if n<1:continue
        support=support_by_source[a]
        for corr in bank[i][a]:
            if corr is None:continue
            if map_h is not None and corr.hypothesis!=map_h[a]:continue
            D=corr.Z
            beta=projected_defect(menu,C,i,a,D,support)
            h2=max(float(np.max(np.sum(D*D,axis=0))),1e-12)
            variance=alpha*alpha*h2/n
            score=alpha*alpha*beta*beta+variance if criterion else variance
            options.append((score,corr,n,{'bias':alpha*beta,'variance':variance}))
    ng=min(remaining,int(np.floor((budget+1e-9)/menu.gold_prices[i])))
    if ng:
        finite=(remaining-ng)/(max(remaining-1,1))
        variance=alpha*alpha*finite/ng
        options.append((variance,gold_correction(C),ng,{'bias':0.,'variance':variance}))
    if not options:raise ValueError('Insufficient budget for any remaining-pool estimator')
    return sorted(options,key=lambda o:(o[0],o[1].source,o[1].hypothesis,o[2]))


def acquire_policy(store,C,p,*,policy='full',fraction=.1,seed=0,audit_fraction=.35,
                   audit_cap=32,fixed_audits=8,fixed_source=1,calibration_source=3,
                   delta_Q=.01,delta_M=.05,Rmax=4.,max_epochs=1,mix_mass=None,mix_sources=(1,2)):
    from stochastic_calibration import FiniteCalibration
    from stochastic_moments import make_correction_bank,freeze_moment_plan,acquire_moment
    start_cpu,start_wall=time.process_time(),time.perf_counter()
    menu=store.menu;X=store.X_by_client
    budgets=np.array([fraction*len(x)*g for x,g in zip(X,menu.gold_prices)])
    cal=(SeparateCalibration(menu,delta_Q,max_epochs) if policy=='no_transfer'
         else FiniteCalibration(menu,delta_Q=delta_Q,max_epochs=max_epochs,epoch=store.epoch))
    bank=make_correction_bank(menu,C,Rmax=Rmax)
    if policy=='no_transfer':
        quotient={a:build_task_quotient(menu,C,bank,production_sources=(a,))
                  for a in range(menu.n_sources)}
    else:
        quotient=build_task_quotient(menu,C,bank,
                   production_sources=(fixed_source,) if policy.startswith('fixed') else None)
    rng=np.random.default_rng(np.random.SeedSequence([seed,61721]))
    spent=np.zeros(menu.n_clients);audit_records=[]
    supports0=[tuple(range(menu.n_hypotheses)) for a in range(menu.n_sources)]
    for i,x in enumerate(X):
        if policy in ('gold_bank','oracle_gold','criterion_removed','no_calibration'):
            continue
        if policy=='oracle_channel':continue
        def options():
            return local_options(menu,C,bank,i,[confidence_for(cal,i,a) for a in range(menu.n_sources)],
                                 budgets[i]-spent[i],len(store.remaining(i)),len(x),
                                 fixed_source=(fixed_source if policy.startswith('fixed') else None))
        # For tasks already supported by a cheap source, calibration has no
        # necessary orientation value. The score explicitly accounts for cost.
        initial=options()[0]
        task_already_supported=initial[3]['bias']<1e-10 and initial[1].source>=0
        if task_already_supported and policy not in ('fixed_uniform','fixed_deep'):
            continue
        if policy in ('fixed_uniform','fixed_deep','fixed_mixture'):
            count=min(fixed_audits,len(x),int(budgets[i]*audit_fraction/(menu.gold_prices[i]+menu.prices[i,calibration_source])))
            if count:
                ids=rng.choice(len(x),count,replace=False)
                for rec in store.audit_many(i,ids,calibration_source):
                    cal.update(rec);spent[i]+=rec.gold_price+rec.tool_price
                    audit_records.append({'client':i,'case':rec.case,'source':rec.source,'kind':'fixed_new','cost':rec.gold_price+rec.tool_price})
            continue
        # Low budgets can rationally choose a direct-label estimator without
        # paying a calibration pilot; threshold is selected on development only.
        if fraction<.025:continue
        for t in range(audit_cap):
            best=options()[0]
            if policy=='confidence_heuristic' and max(float(np.max(posterior_for(cal,i,a))) for a in (0,1,2,3))>=.9:
                break
            # A task-correct weak design is available; further reliability
            # learning cannot remove its zero task bias in this dictionary.
            if best[1].source>=0 and best[3]['bias']<1e-10:break
            room=min(budgets[i]*audit_fraction-spent[i],budgets[i]-spent[i]-menu.gold_prices[i])
            if room<=0:break
            allowed=(0,1,2,3)
            proposal=choose_audit(store,cal,i,room,rng,allowed,quotient=quotient)
            if proposal is None:break
            case,source,kind,gain=proposal
            rec=store.audit(i,case,source);cal.update(rec)
            cost=rec.gold_price+rec.tool_price;spent[i]+=cost
            audit_records.append({'client':i,'case':case,'source':source,'kind':kind,'cost':float(cost),'expected_information':gain})
    choices=[];counts=[];supports=[];allocation=[]
    for i,x in enumerate(X):
        sup=[confidence_for(cal,i,a) for a in range(menu.n_sources)]
        # The oracle branch is set by the evaluator wrapper, never by normal policy.
        if policy=='oracle_channel':
            h=int(store.oracle_information_for_benchmark[i])
            sup=[(h,) for a in range(menu.n_sources)]
        if policy in ('gold_bank','oracle_gold'):
            from stochastic_moments import gold_correction
            correction=gold_correction(C)
            n=min(len(x),int(np.floor((budgets[i]+1e-9)/menu.gold_prices[i])))
            best=(0.,correction,n,{'bias':0.,'variance':float('nan')})
        else:
            map_h=({a:int(np.argmax(posterior_for(cal,i,a))) for a in range(menu.n_sources)}
                   if policy=='confidence_heuristic' else None)
            scoring_support=[(map_h[a],) for a in range(menu.n_sources)] if map_h is not None else sup
            best=local_options(menu,C,bank,i,scoring_support,budgets[i]-spent[i],len(store.remaining(i)),len(x),
                    criterion=policy!='criterion_removed',
                    fixed_source=fixed_source if policy.startswith('fixed') else None,map_h=map_h)[0]
            if policy=='fixed_mixture' and mix_mass is not None:
                from stochastic_moments import gold_correction
                mass=float(mix_mass);aa,bb=map(int,mix_sources);remaining=len(store.remaining(i));alpha=remaining/len(x)
                room=budgets[i]-spent[i]
                na=min(remaining,int(np.floor((mass*room+1e-9)/menu.prices[i,aa])))
                nb=min(remaining,int(np.floor(((1-mass)*room+1e-9)/menu.prices[i,bb])))
                candidates=[]
                if min(na,nb)>0:
                    for h in range(menu.n_hypotheses):
                        ca,cb=bank[i][aa][h],bank[i][bb][h]
                        beta=max(float(np.linalg.norm(mass*ca.Z@menu.kernels[i][u][aa]+(1-mass)*cb.Z@menu.kernels[i][u][bb]-C,axis=0).max()) for u in confidence_for(cal,i,aa))
                        v=alpha**2*(mass**2*ca.max_column_norm**2/na+(1-mass)**2*cb.max_column_norm**2/nb)
                        candidates.append((alpha**2*beta**2+v,[{'correction':ca,'mass':mass},{'correction':cb,'mass':1-mass}],[na,nb],{'bias':alpha*beta,'variance':v}))
                ng=min(remaining,int(np.floor((room+1e-9)/menu.gold_prices[i])))
                if ng:
                    v=alpha**2*(remaining-ng)/max(remaining-1,1)/ng
                    candidates.append((v,gold_correction(C),ng,{'bias':0.,'variance':v}))
                if candidates:best=min(candidates,key=lambda q:q[0])
        choices.append(best[1]);counts.append(best[2]);supports.append(tuple(sorted(set(h for s in sup for h in s))))
        if isinstance(best[1],list):
            source_description=[v['correction'].source for v in best[1]]
            hypothesis_description=[v['correction'].hypothesis for v in best[1]]
        else:source_description=best[1].source;hypothesis_description=best[1].hypothesis
        allocation.append({'client':i,'source':source_description,'correction_hypothesis':hypothesis_description,
                           'count':best[2],'calibration_cost':float(spent[i]),'local_budget':float(budgets[i]),
                           'source_supports':[list(s) for s in sup],'selection_score':float(best[0])})
    # Separate sets are conservatively unioned for the shared plan API. This
    # avoids pretending that evidence about another source was transferred.
    # Its source-specific set is used for the chosen correction below.
    supports=[(confidence_for(cal,i,c[0]['correction'].source) if isinstance(c,list) else
               confidence_for(cal,i,c.source) if c.source>=0 else tuple(range(menu.n_hypotheses)))
              for i,c in enumerate(choices)] if policy!='oracle_channel' else [tuple([int(h)]) for h in store.oracle_information_for_benchmark]
    plan=freeze_moment_plan(menu,X,p,C,[store.known(i) for i in range(menu.n_clients)],supports,choices,counts,
                           delta_M=delta_M,delta_Q=delta_Q,epoch=store.epoch,
                           remaining_budget=float(budgets.sum()-store.total_cost))
    acquired=acquire_moment(store,plan,index_seed=seed+81923)
    if store.total_cost>float(budgets.sum())+1e-7:raise ArithmeticError('Whole-run hard budget exceeded')
    for i,B in enumerate(budgets):
        if sum(row['price'] for row in store.ledger if row.get('client')==i)>B+1e-7:
            raise ArithmeticError('Local hard budget exceeded')
    quotient_record=({str(a):q.record() for a,q in quotient.items()}
                     if isinstance(quotient,dict) else quotient.record())
    result={'moment':acquired,'allocation':allocation,'calibration':cal.record(),'audits':audit_records,
            'audit_planning':'task quotient mutual information per actual audit price',
            'task_quotient':quotient_record,
            'policy':policy,'budget':float(budgets.sum()),'resources':store.resources(),
            'controller_and_acquisition_cpu_seconds':time.process_time()-start_cpu,
            'controller_and_acquisition_wall_seconds':time.perf_counter()-start_wall}
    return result
