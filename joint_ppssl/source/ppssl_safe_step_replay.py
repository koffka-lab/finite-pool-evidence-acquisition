"""Reconstruct paid PP-SSL banks and use a lambda-uniform sampled-H step.

No acquisition function or hidden-label interface is called here. The two
endpoint Grams bound the softmax Hessian for every frozen lambda in [0,1].
This does not assert convergence of the changing-lambda reused-bank objective.
"""
from __future__ import annotations
import time
import numpy as np
from charged_multifidelity import PPClientBank,ChargedPPBank,pp_components


def reconstruct_paid_ppbank(public,paid,C):
 cpu0,wall0=time.process_time(),time.perf_counter();C=np.asarray(C,float)
 saved=paid['acquisition']['bank'];p=np.asarray(paid['original_client_weights'],float)
 if not np.array_equal(public.weights,p):raise ValueError('Original client weights changed')
 if C.ndim!=2 or not np.allclose(C.sum(0),1.):raise ValueError('Invalid fixed ontology')
 gold=[{} for _ in public.train];teacher={}
 for event in paid['ledger']:
  i=event.get('client')
  if event['operation']=='gold':
   for j,y in zip(event['ids'],event['labels']):
    if j in gold[i] and gold[i][j]!=y:raise ValueError('Contradictory saved trusted labels')
    gold[i][j]=y
  elif event['operation']=='tool' and event['phase'] in ('pp_ssl_labeled_teacher','pp_ssl_unlabeled_teacher'):
   for j,u in zip(event['ids'],event['outcomes']):
    key=(i,event['source'],event['phase'],j)
    if key in teacher:raise ValueError('Ambiguous duplicated saved teacher observation')
    teacher[key]=u
 banks=[];r=C.shape[0];d=public.train[0].shape[1];G0=np.zeros((d,d));G1=np.zeros_like(G0)
 for i,(x,entry) in enumerate(zip(public.train,saved['clients'])):
  if entry['client']!=i or entry['original_pool_size']!=len(x) or entry['original_client_weight']!=p[i]:
   raise ValueError('Original client/pool identity changed')
  A=np.array(entry['pilot_ids'],int);L=np.array(entry['labeled_ids'],int);U=np.array(entry['unlabeled_ids'],int)
  for ids,count in ((A,entry['pilot_count']),(L,entry['labeled_count']),(U,entry['unlabeled_count'])):
   if len(ids)!=count or len(set(ids))!=count or not set(ids)<=set(range(len(x))):raise ValueError('Invalid saved bank indices')
  if set(A)&set(L) or set(A)&set(U) or set(L)&set(U):raise ValueError('Paid banks must be disjoint')
  remaining=np.setdiff1d(np.arange(len(x)),A);alpha=len(remaining)/len(x)
  if abs(alpha-entry['alpha'])>1e-14:raise ValueError('Original remaining-pool mass changed')
  if not set(A)|set(L)<=set(gold[i]):raise ValueError('Trusted target was not paid')
  D=np.asarray(entry['teacher_decoder'],float);a=entry['source']
  if D.shape[0]!=r or np.min(D)<-1e-12 or not np.allclose(D.sum(0),1.):raise ValueError('Invalid frozen teacher decoder')
  Ta=C[:,np.array([gold[i][int(j)] for j in A],int)].T
  Tl=C[:,np.array([gold[i][int(j)] for j in L],int)].T
  if not entry['gold_only_fallback']:
   Fl=D[:,np.array([teacher[i,a,'pp_ssl_labeled_teacher',int(j)] for j in L],int)].T
   Fu=D[:,np.array([teacher[i,a,'pp_ssl_unlabeled_teacher',int(j)] for j in U],int)].T
  else:Fl=np.zeros((len(L),r));Fu=np.zeros((len(U),r))
  b=PPClientBank(float(p[i]),len(x),x[A],Ta,x[L],Tl,Fl,x[U],Fu,D,A,L,U,remaining);banks.append(b)
  pilot=p[i]/len(x)*x[A].T@x[A]
  labeled=p[i]*alpha*x[L].T@x[L]/len(L) if len(L) else np.zeros_like(G0)
  unlabeled=p[i]*alpha*x[U].T@x[U]/len(U) if len(U) and len(L) else labeled
  G0+=pilot+labeled;G1+=pilot+unlabeled
 eig0=float(np.linalg.eigvalsh(G0)[-1]);eig1=float(np.linalg.eigvalsh(G1)[-1]);Lsafe=.5*max(eig0,eig1)
 if not np.isfinite(Lsafe) or Lsafe<=0:raise ValueError('Positive sampled-H smoothness required')
 original=paid['summaries'][0]
 if abs(sum(e['price'] for e in paid['ledger'])-original['expenditure'])>1e-7:raise ValueError('Saved tariff does not reconcile')
 bank=ChargedPPBank(tuple(banks),C,saved,paid['resources'])
 setup={'sampled_safe_L':Lsafe,'safe_step':1/Lsafe,'lambda0_gram':G0.tolist(),'lambda1_gram':G1.tolist(),
        'lambda0_gram_top_eigenvalue':eig0,'lambda1_gram_top_eigenvalue':eig1,
        'original_public_L':original['public_L'],'safe_to_public_L_ratio':Lsafe/original['public_L'],
        'n_clients':len(banks),'original_p':p.tolist(),'original_N':[len(x) for x in public.train],
        'bank_setup_cpu_seconds':time.process_time()-cpu0,'bank_setup_wall_seconds':time.perf_counter()-wall0,
        'logical_curvature_setup_bytes':int((2*len(banks)*d*d+len(banks))*8),
        'curvature_payload_scope':'Two symmetric endpoint Grams sent as full float64 d-by-d matrices per client plus scalar step broadcast; no symmetry compression assumed.',
        'step_scope':'For each fixed lambda in [0,1], Hessian is bounded by one half of the convex combination of the two saved endpoint Grams.',
        'changing_lambda_convergence_claim':False,'fresh_batch_unbiased_update_claim':False}
 return bank,setup


def train_safe_trajectory(bank,setup,round_grid):
 cpu0,wall0=time.process_time(),time.perf_counter();step=setup['safe_step'];W=np.zeros((bank.C.shape[0],bank.clients[0].X_pilot.shape[1]))
 lam=1.;sumsq=0.;models={};records={};history=[]
 for t in range(1,max(round_grid)+1):
  g,d=pp_components(W,bank);grad=g+lam*d;used=lam;W-=step*grad
  derivative=2*float(np.sum(grad*d));sumsq+=derivative**2
  if sumsq>0:lam=float(np.clip(lam-derivative/np.sqrt(2*sumsq),0,1))
  if not np.isfinite(W).all():raise FloatingPointError('Nonfinite safe-step PP-SSL predictor')
  history.append({'round':t,'lambda_used':used,'lambda_next':lam,'power_derivative':derivative,'power_sum_squares':sumsq,'gradient_norm':float(np.linalg.norm(grad))})
  if t in round_grid:
   models[t]=W.copy();records[t]={'rounds':t,'step':step,'online_lambda':lam,'lambda_used_last_step':used,
      'training_cpu_seconds':time.process_time()-cpu0,'training_wall_seconds':time.perf_counter()-wall0,
      'logical_training_bytes':int(t*(2*len(bank.clients)+1)*W.size*8),
      'sampled_safe_L':setup['sampled_safe_L'],'uniform_lambda_step':True}
 return models,records,history
