"""Frozen bias-qualified pilot development with fully metered fresh banks."""
from __future__ import annotations
import argparse, gzip, hashlib, json, os, re, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from feature_overlap_world import FeatureOverlapWorld
from incident_world import COARSE
from federated_learning import FederatedFeatures, feature_digest, evaluate
from family_unknown_evidence import build_unknown_family_menu
from stochastic_evidence import PaidEvidenceStore
from pilot_residual_controller import acquire_residual_policy
from charged_multifidelity import acquire_prediction_powered
from pilot_recycling_replay import build_reference_operator
from pilot_recycling_stable_replay import build_online_reference, train_common
from historical_pilot_recycling_20261208 import build_historical_recycled,build_blended_ppssl,train_blended_ppssl
from run_pilot_recycling_development import SOURCES as BASE_SOURCES, plain

ROOT = Path(__file__).resolve().parent
STUDY = 'kais_historical_recycling_development_20261208'
SOURCES = sorted(set(BASE_SOURCES + ['pilot_recycling_stable_replay.py',
    'historical_pilot_recycling_20261208.py', 'run_historical_recycling_20261208.py',
    'HISTORICAL_RECYCLING_PROTOCOL_20261208.md']))

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hashes(): return {n:sha(ROOT/n) for n in SOURCES}
def atomic(p, data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_bytes(data);os.replace(q,p)
def jwrite(p, obj): atomic(p,json.dumps(plain(obj),separators=(',',':'),allow_nan=False).encode())

def freeze():
    oldpath=ROOT/'results/kais_pilot_recycling_development_02/config.json'
    selpath=ROOT/'reports/kais_pilot_recycling_development_02/selected_development_settings.csv'
    old=json.loads(oldpath.read_text());sel=pd.read_csv(selpath)
    entries={x['bank_id']:x for x in old['paid_banks']};recipes=[]
    for sigma in [.3,.5]:
      for task in ['coarse','fine']:
       for cap in [.05,.1]:
        cell=f's{str(sigma).replace(".","p")}_{task}_b{str(cap).replace(".","p")}'
        for family in ['calibrated_adaptive','calibrated_fixed','empirical_gold','standard_PPSSL']:
            row=sel[(sel.feature_sigma==sigma)&(sel.ontology==task)&(sel.reference_budget_fraction==cap)&(sel.selection_family==family)]
            if len(row)!=1:raise ValueError('Ambiguous completed development choice')
            row=row.iloc[0]
            job=next(x for x in old['jobs'] if x['setting_id']==row.setting_id)
            entry=entries[job['parent_bank_id']];method=entry['parent_recipe']
            candidate=family.startswith('calibrated_')
            recipes.append({'recipe_id':cell+'__'+family,'cell_id':cell,
                'feature_sigma':sigma,'ontology':task,'reference_budget_fraction':cap,
                'budget_fraction':cap-.001 if candidate else cap,
                'family':'matched_PPSSL' if family=='standard_PPSSL' else family,'candidate':candidate,'method':method,
                'selected_parent_setting':row.setting_id,
                'multipliers':[0.,.5,1.,1.5,2.] if candidate or family=='standard_PPSSL' else [None]})
    cfg={'study':STUDY,'frozen_development':True,'frozen_final':False,
        'seeds':list(range(7101,7109)),'feature_sigmas':[.3,.5],
        'round_grid':[1,2,5,10,20,40,75,150,300,600,1200],
        'recipes':recipes,'expected_banks':256,'expected_trajectories':1024,
        'expected_checkpoint_rows':11264,'source_sha256':hashes(),
        'selection_provenance':{str(p.relative_to(ROOT)):sha(p) for p in [oldpath,selpath]},
        'family_rates':[.10,.55,.65],'fine_profiles':[[.10,.08,.03],[.55,.20,.08],[.65,.20,.08]],
        'delta_Q':.01,'delta_M':.05,'common_controller':{'pilot_rounds':150,'audit_fraction':.2,'audit_cap':64},
        'primary_prices':{'process_seconds':10.,'logical_bytes':1e-6},
        'price_grid':{'process_seconds':[0.,1.,10.,100.,1000.],'logical_bytes':[0.,1e-6,1e-4]},
        'reserved_worlds_accessed':False,'theorem_scope':'Bias-qualified fixed-model mixture; no exact unbiasedness, pilot-control orthogonality or uniform-in-model certificate',
        'selection':'Mean development CE, complete computation, rounds, identifier; after all jobs',
        'execution':{'workers_max':3,'blas_threads':1,'all_outcomes_retained':True}}
    p=ROOT/'designs'/f'{STUDY}.json'
    if p.exists():raise FileExistsError('Frozen design already exists')
    jwrite(p,cfg);return p

def acquire(ctx, recipe, cfg):
    start_c,start_w=time.process_time(),time.perf_counter()
    X,p,public=ctx['X'],ctx['p'],ctx['public'];method=recipe['method']
    C=np.eye(12) if recipe['ontology']=='fine' else COARSE
    gram=sum(pi*x.T@x/len(x) for pi,x in zip(p,X));L=float(.5*np.linalg.eigvalsh(gram)[-1])
    store=PaidEvidenceStore(ctx['menu'],X,ctx['labels'],ctx['truth'],seed=ctx['seed']+21293)
    if method['policy']=='ppssl_safe':
        pp=acquire_prediction_powered(store,public,C,seed=ctx['seed'],
            budget_fraction=recipe['budget_fraction'],source=method['source'],
            pilot_n=method['pilot_n'],unlabeled_ratio=method['unlabeled_ratio'],delta_Q=cfg['delta_Q'])
        acq={'bank':pp.record,'resources':pp.resources}
        packet=json.dumps(plain(pp.record),separators=(',',':'),allow_nan=False).encode()
        planning=len(packet);aux=0
    else:
        acq=acquire_residual_policy(store,C,p,policy=method['policy'],
            fraction=recipe['budget_fraction'],seed=ctx['seed'],pilot_n=method.get('pilot_n',16),
            fixed_source=method.get('fixed_source',1),delta_Q=cfg['delta_Q'],delta_M=cfg['delta_M'],
            **cfg['common_controller'])
        planning=acq.get('serialized_planner_bytes',0)
        aux=acq.get('extra_logical_communication_bytes',0)-planning
    resources=store.resources()
    if resources['total_cost']>recipe['budget_fraction']*ctx['whole_gold']+1e-7:raise ValueError('Hard cap exceeded')
    # Public request metadata is explicitly serialized and counted once.
    cfgpacket=json.dumps(plain({'method':method,'cap':recipe['budget_fraction'],'ontology':C,'client_weights':p}),separators=(',',':')).encode()
    prefix={'process_seconds':time.process_time()-start_c,'elapsed_seconds':time.perf_counter()-start_w,
            'logical_bytes':resources['serialized_bytes']+planning+aux+len(cfgpacket),
            'query_serialized_bytes':resources['serialized_bytes'],'planning_bytes':planning,
            'auxiliary_bytes':aux,'configuration_bytes':len(cfgpacket)}
    paid={'acquisition':acq,'ledger':store.ledger,'audit_commits':store.commits,
        'resources':resources,'original_client_weights':p.tolist(),
        'summaries':[{'public_L':L,'expenditure':resources['total_cost']}],
        'recipe':recipe,'prefix':prefix,'world_feature_sha256':ctx['feature_sha']}
    return paid,C

def run_bank(ctx,recipe,cfg,out):
    key=f"{ctx['seed']}_{recipe['recipe_id']}";ap=out/'banks'/f'{key}.json.gz'
    if ap.exists():
        paid=json.loads(gzip.decompress(ap.read_bytes()))
        if paid['configuration_sha256']!=cfg['_sha'] or paid['recipe']!=recipe:raise ValueError('Bank lock changed')
    else:
        paid,C=acquire(ctx,recipe,cfg);paid['configuration_sha256']=cfg['_sha']
        atomic(ap,gzip.compress(json.dumps(plain(paid),separators=(',',':'),allow_nan=False).encode(),mtime=0))
    C=np.eye(12) if recipe['ontology']=='fine' else COARSE
    summaries=[];physical=0.
    for mult in recipe['multipliers']:
        suffix='reference' if mult is None else 'gamma'+str(mult).replace('.','p')
        jk=key+'__'+suffix;jp=out/'trajectories'/f'{jk}.json.gz';npz=jp.with_suffix('').with_suffix('.npz')
        if jp.exists() and npz.exists():
            rec=json.loads(gzip.decompress(jp.read_bytes()))
            if rec['configuration_sha256']!=cfg['_sha'] or rec['array_sha256']!=sha(npz) or rec['bank_sha256']!=sha(ap):raise ValueError('Saved trajectory authentication failed')
            summaries.extend(rec['summaries']);continue
        t0,w0=time.process_time(),time.perf_counter()
        variant_packet=json.dumps({'multiplier':mult,'cap':recipe['budget_fraction'],
            'nominal_rule':'uniform16_public_pooling'},separators=(',',':')).encode()
        inherited={**paid['prefix'],'logical_bytes':paid['prefix']['logical_bytes']+len(variant_packet)}
        if recipe['candidate']:
            op=build_historical_recycled(ctx['public'],paid,multiplier=mult,candidate_cap=recipe['budget_fraction'])
        elif recipe['method']['policy']=='ppssl_safe':op=build_blended_ppssl(ctx['public'],paid,C,multiplier=mult,cap=recipe['budget_fraction'])
        else:op=build_reference_operator(ctx['public'],paid)
        trainer=train_blended_ppssl if recipe['method']['policy']=='ppssl_safe' else train_common
        models,timing,history=trainer(op,cfg['round_grid'],inherited=inherited,replay_cpu_start=t0,replay_wall_start=w0)
        physical+=time.process_time()-t0
        eval0=time.process_time();rows=[]
        for t,W in models.items():
            ev=evaluate(W,ctx['TX'],ctx['testlabels'],C,ctx['p'])
            row={'seed':ctx['seed'],**recipe,'multiplier':mult,
                 'setting_id':recipe['recipe_id']+'__'+suffix,'trajectory_id':jk,
                 'expenditure':paid['resources']['total_cost'],
                 'paid_gold':paid['resources']['new_gold_labels'],
                 'tool_calls':paid['resources']['fresh_tool_calls'],**timing[t],
                 **{k:ev[k] for k in ['cross_entropy','accuracy','macro_recall','macro_f1','brier','ece_10_bins']}}
            row['primary_J']=row['expenditure']+10*row['complete_process_seconds']+1e-6*row['complete_logical_bytes'];rows.append(row)
        rec={'configuration_sha256':cfg['_sha'],'bank_sha256':sha(ap),'bank_path':str(ap.relative_to(ROOT)),
             'operator':op.record,'summaries':rows,'power_history':history,
             'evaluation_cpu_seconds':time.process_time()-eval0,'theorem_scope':cfg['theorem_scope']}
        tmp=npz.with_name(npz.name+'.tmp');tmp.parent.mkdir(parents=True,exist_ok=True)
        with tmp.open('wb') as f:np.savez_compressed(f,**{f'W_{t}':W for t,W in models.items()})
        os.replace(tmp,npz);rec['array_sha256']=sha(npz)
        atomic(jp,gzip.compress(json.dumps(plain(rec),separators=(',',':'),allow_nan=False).encode(),mtime=0))
        summaries.extend(rows)
    return summaries,physical

def run_world(payload):
    seed,sigma,cfg,out=payload;out=Path(out)
    world=FeatureOverlapWorld(seed,feature_sigma=sigma)
    X,TX=tuple(x.features for x in world.public_train),tuple(x.features for x in world.public_test)
    p=np.full(8,1/8);public=FederatedFeatures(X,TX,p)
    multipliers=np.array([v.source_prices[0]/40 for v in world.public_train])
    menu=build_unknown_family_menu(8,K=12,groups=4,price_multipliers=multipliers,
        family_rates=cfg['family_rates'],fine_profiles=cfg['fine_profiles'])
    ctx={'seed':seed,'X':X,'TX':TX,'p':p,'public':public,'menu':menu,
         'labels':world.evaluator_labels('train'),'testlabels':world.evaluator_labels('test'),
         'truth':np.random.default_rng(np.random.SeedSequence([seed,91024])).integers(menu.n_hypotheses,size=8),
         'feature_sha':feature_digest(public),'whole_gold':sum(len(x)*g for x,g in zip(X,menu.gold_prices))}
    recipes=[r for r in cfg['recipes'] if r['feature_sigma']==sigma]
    order=np.random.default_rng(np.random.SeedSequence([seed,int(100*sigma),20261208])).permutation(len(recipes))
    allrows=[];physical=0.
    for k in order:
        rows,cost=run_bank(ctx,recipes[k],cfg,out);allrows.extend(rows);physical+=cost
        print(json.dumps({'done_world':seed,'sigma':sigma,'recipe':recipes[k]['recipe_id']}),flush=True)
    return allrows,physical

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.freeze:print(freeze());return
    cp=ROOT/'designs'/f'{STUDY}.json';cfg=json.loads(cp.read_text());cfg['_sha']=sha(cp)
    if cfg['source_sha256']!=hashes() or cfg['seeds']!=list(range(7101,7109)) or not 1<=args.workers<=3:raise ValueError('Frozen source/configuration scope changed')
    for p,h in cfg['selection_provenance'].items():
        if sha(ROOT/p)!=h:raise ValueError('Development selection provenance changed')
    out=ROOT/'results'/STUDY;out.mkdir(parents=True,exist_ok=True)
    for d in ['banks','trajectories','source_snapshot']: (out/d).mkdir(exist_ok=True)
    jwrite(out/'config.json',{k:v for k,v in cfg.items() if k!='_sha'})
    for n,h in cfg['source_sha256'].items():atomic(out/'source_snapshot'/n,(ROOT/n).read_bytes())
    start=time.perf_counter()
    payload=[(s,sig,cfg,str(out)) for s in cfg['seeds'] for sig in cfg['feature_sigmas']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:groups=list(pool.map(run_world,payload))
    rows=[r for x,_ in groups for r in x]
    if len(rows)!=cfg['expected_checkpoint_rows'] or len({(r['trajectory_id'],r['rounds']) for r in rows})!=len(rows):raise ValueError('Incomplete or duplicate result grid')
    jwrite(out/'all_rows.json',rows)
    jwrite(out/'manifest.json',{'complete':True,'configuration_sha256':cfg['_sha'],'banks':len(list((out/'banks').glob('*.json.gz'))),
        'trajectories':len(list((out/'trajectories').glob('*.json.gz'))),'checkpoint_rows':len(rows),
        'driver_wall_seconds':time.perf_counter()-start,'new_physical_fit_seconds':sum(t for _,t in groups),
        'source_sha256':hashes(),'no_reserved_worlds':True})
    print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
