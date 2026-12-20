"""Reproduce a paired first-epoch stopping comparison on the original paid provider."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import sys, json, time, hashlib, math, platform, importlib.metadata, argparse, types, gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'novelty/calibration_stopping'))
from fixed_budget import core, execute_fixed, execute_adaptive
from run_certified_study import defaults

def first_plan(store,p,C,cache,policy,epsilon,cfg,seed):
    """Stop at the first affordable *global* plan along the specified audit path."""
    if policy != 'shared' or store.epoch or store.ledger:
        raise ValueError('Requires fresh shared-calibration request at epoch 0')
    menu, I = store.menu, store.menu.n_clients
    delta = cfg['moment_delta_per_epoch']
    target = delta*(epsilon-1e-9)**2/I
    cal = core.FiniteCalibration(menu,delta_Q=cfg['channel_delta'],max_epochs=2,epoch=0)
    sources = tuple(range(menu.n_sources))
    def plan(i):
        return core.best_local_plan(store,p,C,cache,cal,i,target,sources)
    local = [plan(i) for i in range(I)]
    shares = [cfg['cumulative_cap_fractions'][0]*len(x)*g
              for x,g in zip(store.X_by_client,menu.gold_prices)]
    cap = sum(shares)
    audits, path = [], []
    rng = np.random.default_rng(np.random.SeedSequence([seed,0,640221]))
    def can_stop():
        cost = store.total_cost + sum(t['cost'] for t in local)
        bound = sum(t['bias'] for t in local) + math.sqrt(sum(t['variance'] for t in local)/delta)
        path.append([float(cost),float(bound)])
        return cost <= cap + 1e-8 and bound <= epsilon + 1e-10
    ready = can_stop()
    for i in range(I):
        if ready: break
        spent = 0.
        for _ in range(cfg['audit_cap_per_client_epoch']):
            # Keep the original ordering. Skip a client when its own plan
            # already fits its nominal share. The return test is global.
            if local[i]['cost'] + spent <= shares[i] + 1e-9:
                break
            room = cfg['audit_share']*shares[i] - spent
            proposal = core.choose_audit(store,cal,i,room,rng,C,sources)
            if proposal is None: break
            j,a,kind,gain,price = proposal
            receipt = store.audit(i,j,a)
            cal.update(receipt)
            actual = receipt.gold_price + receipt.tool_price
            if abs(actual-price)>1e-8: raise ArithmeticError('Price mismatch')
            spent += actual
            audits.append(dict(client=i,case=j,source=a,kind=kind,price=actual,information=gain))
            # Only client i saw new information. Other cached plans are unchanged.
            local[i] = plan(i)
            ready = can_stop()
            if ready: break
    supports = [[list(map(int,core.supports(cal,i,a))) for a in sources] for i in range(I)]
    return local,delta,audits,supports,{'cost_and_radius_path':path,'affordable':bool(ready)}

execute_first = types.FunctionType(core.execute_policy.__code__,
    {**core.execute_policy.__globals__,'plan_channel_policy':first_plan},
    name='execute_first',argdefs=core.execute_policy.__defaults__,closure=core.execute_policy.__closure__)

def encoded(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def protocol():
    paths = [HERE/'experiment.py', ROOT/'novelty/calibration_stopping/fixed_budget.py',
             ROOT/'certified/certified_core.py',ROOT/'certified/run_certified_study.py']
    paths += sorted((ROOT/'certified/vendor').glob('*.py'))
    c = defaults()
    c.update(study='first_affordable_20261220',development_seeds=[],
        confirmation_seeds=list(range(731220001,731220065)),
        policies=['adaptive','fixed','first'], max_workers=4,
        fixed_budgets={'0.05':48,'0.10':64,'0.20':64},
        fixed_origin='Prior 12-world development selections for coarse and fine in both tasks',
        first_rule='Visit clients in stored order, moving on at local affordability, audit cap, or no action. Check global certifiability and affordability before purchases and after every audit. Stop when first feasible on this path.',
        executed_epochs=[0],primary_radius=0.10,
        selection='Fresh synthetic worlds after local design lock. No tuning or case exclusions.',
        uncertainty='Two-sided exact marginal 95% return intervals and exact paired discordance tests. 20000 paired whole-world resamples. Separate simultaneous max-standardized 95% intervals for 12 actual-tariff and 12 jointly-successful tariff contrasts, comparator minus adaptive in census percentage points. Omit intervals for zero variation or missing joint denominators. CPU and payload descriptive.',
        bootstrap_seed=731220999,bootstrap_replicates=20000,
        environment={'python':platform.python_version(),**{k:importlib.metadata.version(k) for k in ('numpy','scipy','threadpoolctl')}},
        source_sha256={str(q.relative_to(ROOT)):sha(q.read_bytes()) for q in paths})
    return c

def run_world(inp):
    seed, out, lock = inp
    cfg=protocol()
    if sha(encoded(cfg))!=lock: raise ValueError('Source or protocol changed')
    threadpool_limits(limits=1)
    cpu,wall = time.process_time(),time.perf_counter()
    X,p,menu,labels,truths,meta = core.make_world(seed,cfg)
    tasks={'coarse':menu.coarse,'fine':np.eye(menu.K)}
    moments={t:sum(p[i]/len(x)*C[:,labels[i]]@x for i,x in enumerate(X)) for t,C in tasks.items()}
    caches={t:core.CorrectionCache(menu,C) for t,C in tasks.items()}
    meta['target_hashes']={t:core.array_hash(m) for t,m in moments.items()}
    meta['seed']=seed
    jobs=list(product(cfg['tasks'],cfg['radii'],cfg['policies']))
    order=np.random.default_rng(np.random.SeedSequence([seed,731220777])).permutation(len(jobs))
    path=out/f'{seed}.jsonl.gz'
    if path.exists(): raise ValueError('Refusing overwrite')
    with gzip.open(path.with_suffix('.tmp'),'wb',compresslevel=1) as f:
        f.write(encoded(meta)+b'\n')
        for idx in order:
            task,eps,arm=jobs[idx]
            store=core.PaidEvidenceStore(menu,X,labels,truths[0],seed=seed)
            s=int(seed+round(eps*10000)+(0 if task=='coarse' else 100000))
            args=store,p,tasks[task],caches[task]
            if arm=='adaptive': r=execute_adaptive(*args,eps,cfg,s)
            elif arm=='fixed': r=execute_fixed(*args,eps,cfg,s,cfg['fixed_budgets'][f'{eps:.2f}'])
            else: r=execute_first(*args,'shared',eps,cfg,s,None)
            # Post-acquisition evaluation only.
            error=float(np.linalg.norm(np.asarray(r['moment'])-moments[task])) if r['success'] else None
            r.update(seed=seed,task=task,epsilon=eps,arm=arm,actual_error=error,
                     census=meta['gold_census_tariff'],target_hash=meta['target_hashes'][task])
            for x in r['ledger']:
                x.pop('cpu_seconds'); x.pop('wall_seconds')
            counts=[sum(x['client']==i for x in r['audits']) for i in range(len(X))]
            costs=[sum(x['price'] for x in r['audits'] if x['client']==i) for i in range(len(X))]
            if any(n>cfg['audit_cap_per_client_epoch'] or
                   costs[i]>cfg['audit_share']*cfg['cumulative_cap_fractions'][0]*len(X[i])*menu.gold_prices[i]+1e-8
                   for i,n in enumerate(counts)): raise ArithmeticError('Calibration cap')
            if abs(sum(costs)+r['production_planned_cost']*r['success']-r['total_cost'])>1e-6:
                raise ArithmeticError('Unreconciled ledger')
            if arm=='first':
                path_checks=[a<=r['cumulative_cap']+1e-8 and b<=eps+1e-10 for a,b in r['diagnostics']['cost_and_radius_path']]
                if len(path_checks)!=len(r['audits'])+1 or any(path_checks[:-1]) or path_checks[-1]!=r['success']:
                    raise ArithmeticError('Not the first affordable plan')
            f.write(encoded(r)+b'\n')
        f.write(encoded(dict(cpu=time.process_time()-cpu,wall=time.perf_counter()-wall))+b'\n')
    path.with_suffix('.tmp').replace(path)
    print(seed,round(time.process_time()-cpu,3),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','run'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--workers',default=4,type=int,choices=range(1,5))
    a=parser.parse_args()
    lock=HERE/'protocol.json'
    cfg=protocol()
    if a.action=='freeze':
        with lock.open('x') as f: json.dump(cfg,f,indent=2,sort_keys=True)
        print(sha(lock.read_bytes()))
    else:
        if not a.output or encoded(cfg)!=encoded(json.loads(lock.read_bytes())):
            raise ValueError('Supply fresh output directory and exactly match locked source and design')
        a.output.mkdir(parents=True,exist_ok=False)
        t=time.perf_counter()
        start=datetime.now(timezone.utc).isoformat()
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(run_world,[(s,a.output,sha(encoded(cfg))) for s in cfg['confirmation_seeds']]))
        (a.output/'execution.json').write_bytes(encoded(dict(start_utc=start,
            elapsed=time.perf_counter()-t,workers=a.workers,protocol_sha256=sha(lock.read_bytes()),
            host=platform.platform(),end_utc=datetime.now(timezone.utc).isoformat())))
