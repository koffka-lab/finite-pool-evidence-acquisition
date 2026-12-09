"""One separately locked confirmation of the development-selected variant family."""
from __future__ import annotations
import argparse,json,os,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import run_historical_recycling_20261208 as core
from feature_overlap_world import FeatureOverlapWorld
from federated_learning import FederatedFeatures,feature_digest
from family_unknown_evidence import build_unknown_family_menu

ROOT=core.ROOT
STUDY='kais_historical_recycling_confirmation_20261208'
SOURCES=sorted(set(core.SOURCES+['run_historical_confirmation_20261208.py',
    'analyze_historical_confirmation_20261208.py']))
def hashes():return {n:core.sha(ROOT/n) for n in SOURCES}

def freeze():
    selection=ROOT/'reports'/core.STUDY/'selected_settings.csv'
    devpath=ROOT/'designs'/f'{core.STUDY}.json';dev=json.loads(devpath.read_text())
    summarypath=ROOT/'reports'/core.STUDY/'summary.json';summary=json.loads(summarypath.read_text())
    if summary['loss_mean_wins']!=16 or summary['J_mean_wins']!=16:
        raise ValueError('This confirmation was planned only after all development mean comparisons improve')
    choices=pd.read_csv(selection);recipes=[]
    for row in choices.to_dict('records'):
        old=next(r for r in dev['recipes'] if r['recipe_id']==row['setting_id'].split('__gamma')[0].split('__reference')[0])
        suffix=row['setting_id'].split('__')[-1]
        multiplier=None if suffix=='reference' else float(suffix.removeprefix('gamma').replace('p','.'))
        recipes.append({**old,'multipliers':[multiplier],'selected_rounds':int(row['rounds']),
            'selected_setting_id':row['setting_id'],'selected_role':row['selected_family']})
    if len(recipes)!=24 or len({r['recipe_id'] for r in recipes})!=24:raise ValueError('One candidate and two references per cell required')
    cfg={k:v for k,v in dev.items() if k not in ['source_sha256','seeds','recipes','study','frozen_development','frozen_final','expected_banks','expected_trajectories','expected_checkpoint_rows','selection_provenance']}
    cfg.update(study=STUDY,frozen_development=False,frozen_final=True,
        seeds=list(range(7801,7881)),recipes=recipes,expected_banks=1920,
        expected_trajectories=1920,expected_checkpoint_rows=1920,
        source_sha256=hashes(),selection_provenance={str(p.relative_to(ROOT)):core.sha(p) for p in [selection,devpath,summarypath]},
        selection='The per-cell policy, gamma, acquisition cap and checkpoint were fixed on the complete development grid before independent world generation.',
        world_count_reason='80 independent paired worlds fixed upfront, doubling the earlier40-world study while reducing mean-estimation standard error by approximately sqrt(2) at unchanged variance. No optional extension or stopping is permitted.',
        uncertainty={'method':'approximate paired whole-world bootstrap maximum absolute centered mean divided by original standard error; no finite-sample coverage guarantee',
            'replicates':20000,'seed':2026120801,'confidence':.95,'family_size':32,
            'coordinates':'16 candidate-minus-reference loss contrasts and16 primary-J contrasts',
            'same_resamples_for_all_cells_methods_endpoints':True,'quantile_method':'higher',
            'zero_variance_nonidentity':'Inferential bounds unavailable; report constant observed contrast without confidence claim'},
        primary_claim='Observed means and simultaneous support reported separately; no minimum percentage threshold; any negative paired loss difference is an observed gain, whereas simultaneous superiority additionally needs its upper bound<0.',
        outcome_commitment='Keep every world/cell/reference. No source, gamma, budget, checkpoint, price or interval-family change after prediction outcomes. Earlier exposed confirmation remains immutable.',
        earlier_exposed_worlds=list(range(7601,7641)),unopened_original_reserved_worlds=list(range(7201,7221)))
    p=ROOT/'designs'/f'{STUDY}.json'
    if p.exists():raise FileExistsError('Frozen confirmation already exists')
    core.jwrite(p,cfg);return p

def run_world(payload):
    seed,sigma,cfg,out=payload;out=Path(out)
    if seed not in range(7801,7881) or sigma not in [.3,.5]:raise ValueError('Outside new locked confirmation')
    world=FeatureOverlapWorld(seed,feature_sigma=sigma)
    X,TX=tuple(v.features for v in world.public_train),tuple(v.features for v in world.public_test)
    p=np.full(8,1/8);public=FederatedFeatures(X,TX,p)
    menu=build_unknown_family_menu(8,K=12,groups=4,
        price_multipliers=np.array([v.source_prices[0]/40 for v in world.public_train]),
        family_rates=cfg['family_rates'],fine_profiles=cfg['fine_profiles'])
    ctx={'seed':seed,'X':X,'TX':TX,'p':p,'public':public,'menu':menu,
        'labels':world.evaluator_labels('train'),'testlabels':world.evaluator_labels('test'),
        'truth':np.random.default_rng(np.random.SeedSequence([seed,91024])).integers(menu.n_hypotheses,size=8),
        'feature_sha':feature_digest(public),'whole_gold':sum(len(x)*g for x,g in zip(X,menu.gold_prices))}
    recipes=[r for r in cfg['recipes'] if r['feature_sigma']==sigma]
    order=np.random.default_rng(np.random.SeedSequence([seed,int(sigma*100),2026120801])).permutation(len(recipes))
    rows=[];physical=0.
    for k in order:
        recipe=recipes[k];localcfg={**cfg,'round_grid':[recipe['selected_rounds']]}
        part,cost=core.run_bank(ctx,recipe,localcfg,out);rows.extend(part);physical+=cost
    print(json.dumps({'completed_world':seed,'feature_sigma':sigma,'policies':len(rows)}),flush=True)
    return rows,physical

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');parser.add_argument('--workers',type=int,default=3);args=parser.parse_args()
    if args.freeze:print(freeze());return
    cp=ROOT/'designs'/f'{STUDY}.json';cfg=json.loads(cp.read_text());cfg['_sha']=core.sha(cp)
    if not cfg['frozen_final'] or cfg['source_sha256']!=hashes() or cfg['seeds']!=list(range(7801,7881)) or not 1<=args.workers<=3:raise ValueError('Locked confirmation/source mismatch')
    for p,h in cfg['selection_provenance'].items():
        if core.sha(ROOT/p)!=h:raise ValueError('Frozen selection provenance changed')
    out=ROOT/'results'/STUDY;out.mkdir(parents=True,exist_ok=True)
    for d in ['banks','trajectories','source_snapshot']:(out/d).mkdir(exist_ok=True)
    core.jwrite(out/'config.json',{k:v for k,v in cfg.items() if k!='_sha'})
    for n in SOURCES:core.atomic(out/'source_snapshot'/n,(ROOT/n).read_bytes())
    start=time.perf_counter();payload=[(s,sig,cfg,str(out)) for s in cfg['seeds'] for sig in cfg['feature_sigmas']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:groups=list(pool.map(run_world,payload))
    rows=[r for part,_ in groups for r in part]
    if len(rows)!=1920 or len({r['trajectory_id'] for r in rows})!=1920:raise ValueError('Incomplete independent confirmation')
    core.jwrite(out/'all_rows.json',rows)
    core.jwrite(out/'manifest.json',{'complete':True,'configuration_sha256':cfg['_sha'],'banks':1920,'trajectories':1920,'worlds':80,
        'driver_wall_seconds':time.perf_counter()-start,'new_physical_fit_seconds':sum(x for _,x in groups),'source_sha256':hashes(),
        'all_prespecified_worlds_retained':True,'no_optional_stopping':True})
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
