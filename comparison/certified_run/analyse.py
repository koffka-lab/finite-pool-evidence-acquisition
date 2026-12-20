"""Analyze the complete first-affordable archive with pre-specified paired contrasts."""
import csv
from itertools import product
from experiment import HERE, ROOT, protocol, encoded, sha, np, json, argparse, Path, math
from archive import unpack
from scipy.stats import binomtest

def check(value, msg):
    if not value:
        raise ValueError(msg)

def tariff_equal(a,b):
    return abs(a-b)<=1e-6

def record_row(meta,r,cfg):
    s,t,e,arm=(r[k] for k in ('seed','task','epsilon','arm'))
    key=str((s,t,e,arm))
    check(s==meta['seed'] and r['target_hash']==meta['target_hashes'][t],key+' target')
    check(r['census']==meta['gold_census_tariff'] and r['cumulative_cap']==r['census']*.25,key+' cap')
    check(r['total_cost']<=r['cumulative_cap']+1e-7,key+' spent above cap')
    check(r['certificate_failure_allowance']==cfg['whole_run_delta'] and
          r['delta_m']==cfg['moment_delta_per_epoch'],key+' certificate funding')
    check(all(v['epoch']==0 for v in r['ledger']),key+' epoch')
    check(sum(v['serialized_bytes'] for v in r['ledger'])==r['logical_payload_bytes'],key+' payload')
    rules=r['local_plans']
    check(len(rules)==cfg['n_clients'],key+' incomplete plan')
    bound=sum(p['bias'] for p in rules)+math.sqrt(sum(p['variance'] for p in rules)/r['delta_m'])
    check(abs(bound-r['radius'])<1e-11,key+' certificate')
    planned=sum(v['cost'] for v in rules)
    check(tariff_equal(planned,r['production_planned_cost']),key+' plan')
    audit=sum(v['price'] for v in r['audits'])
    check(tariff_equal(planned+audit,r['planned_complete_cost']),key+' cost commitment')
    check(r['success']==(r['planned_complete_cost']<=r['cumulative_cap']+1e-8 and bound<=e+1e-10),key+' return')
    check((r['moment'] is not None)==(r['actual_error'] is not None)==r['success'],key+' outcome')
    check(tariff_equal(sum(v['price'] for v in r['ledger']),r['total_cost']),key+' ledger total')
    check(tariff_equal(sum(v['price'] for v in r['ledger'] if v.get('phase')=='audit'),audit),key+' ledger audits')
    check(tariff_equal(r['total_cost']-audit,planned if r['success'] else 0.),key+' ledger production')
    check(r['gold_count_total']==sum(len(v.get('new_ids',())) for v in r['ledger']),key+' gold purchase count')
    check(r['tool_count_total']==sum(v.get('fresh_count',0) for v in r['ledger']),key+' tool count')
    check(len(r['audits'])==sum(v['operation']=='tool' and v.get('phase')=='audit' for v in r['ledger']),key+' audit count')
    if arm=='first':
        history=r['diagnostics']['cost_and_radius_path']
        affordable=[x<=r['cumulative_cap']+1e-8 and y<=e+1e-10 for x,y in history]
        check(len(history)==len(r['audits'])+1 and not any(affordable[:-1]) and affordable[-1]==r['success'],key+' first stop')
    if arm=='fixed':
        check(r['diagnostics']['fixed_audit_budget']==cfg['fixed_budgets'][f'{e:.2f}'],key+' fixed selection')
    return dict(seed=s,task=t,radius=e,policy=arm,success=int(r['success']),
        census=r['census'],tariff=r['total_cost'],tariff_pct=100*r['total_cost']/r['census'],
        audit_tariff_pct=100*audit/r['census'],production_tariff_pct=100*planned*r['success']/r['census'],
        audits=len(r['audits']),gold_labels=r['gold_count_total'],tool_calls=r['tool_count_total'],
        certified_bound=r['radius'] if r['success'] else None,error=r['actual_error'],
        miss=int(r['success'] and r['actual_error']>r['radius']+1e-10),
        gold_only_return=int(r['success'] and r['gold_only_estimate']),
        cpu=r['cpu_seconds'],wall=r['wall_seconds'],bytes=r['logical_payload_bytes'],
        science_sha256=sha(encoded({k:v for k,v in r.items() if k not in ('cpu_seconds','wall_seconds')})))

def return_ci(x):
    ci=binomtest(int(x.sum()),len(x)).proportion_ci(.95,method='exact')
    return float(ci.low),float(ci.high)

def cost_intervals(contrasts,masks,draws):
    # Sampling indices are shared by all cells and both comparators.
    points=[]; included=[]; stats=[]; ses=[]
    for j,(d,mask) in enumerate(zip(contrasts,masks)):
        point=float(d[mask].mean()) if mask.any() else None
        points.append([point,None,None])
        if mask.sum()<2: continue
        denominators=mask[draws].sum(1)
        if not np.all(denominators): continue
        vals=(d*mask)[draws].sum(1)/denominators
        se=vals.std(ddof=1)
        if not np.isfinite(se) or se<=1e-14: continue
        included.append(j)
        ses.append(se)
        stats.append(np.abs((vals-point)/se))
    if included:
        q=np.quantile(np.max(stats,axis=0),.95)
        for j,se in zip(included,ses):
            x=points[j][0]
            points[j]=[x,float(x-se*q),float(x+se*q)]
    return points

def contrasts(rows,cfg):
    idx={(r['task'],r['radius'],r['policy'],r['seed']):r for r in rows}
    seeds=cfg['confirmation_seeds']
    allkeys=list(product(cfg['tasks'],cfg['radii'],cfg['policies'],seeds))
    check(len(idx)==len(rows)==len(allkeys) and set(idx)==set(allkeys),'Incomplete or duplicate policy or world')
    summary=[]; paired=[]; differences=[]; masks=[]
    for t,e in product(cfg['tasks'],cfg['radii']):
        arms={}
        for arm in cfg['policies']:
            def col(k):
                return np.array([idx[t,e,arm,s][k] for s in seeds])
            metrics=['tariff_pct','audit_tariff_pct','production_tariff_pct','audits','gold_labels','tool_calls','cpu','wall','bytes']
            a={k:col(k) for k in metrics}
            success=col('success').astype(bool)
            arms[arm]=dict(**a,success=success)
            lo,hi=return_ci(success)
            summary.append(dict(task=t,radius=e,policy=arm,returns=int(success.sum()),low=lo,high=hi,
                misses=int(col('miss').sum()),gold_only=int(col('gold_only_return').sum()),
                failed_cost_pct=float(a['tariff_pct'][~success].mean()) if (~success).any() else None,
                **{'mean_'+k:float(v.mean()) for k,v in a.items()}))
        a=arms['adaptive']
        for other in ['fixed','first']:
            b=arms[other]
            both=a['success'] & b['success']
            won=int((a['success'] & ~b['success']).sum())
            lost=int((b['success'] & ~a['success']).sum())
            d=b['tariff_pct']-a['tariff_pct']
            differences.append(d);masks.append(both)
            row=dict(task=t,radius=e,comparator=other,both=int(both.sum()),adaptive_only=won,other_only=lost,
                     neither=int((~(a['success']|b['success'])).sum()),
                     exact_p=float(binomtest(won,won+lost).pvalue) if won+lost else 1.,
                     cheaper=int((d[both]>1e-10).sum()),costlier=int((d[both]<-1e-10).sum()),
                     tied=int((np.abs(d[both])<=1e-10).sum()))
            for k in ('tariff_pct','audits','cpu'):
                row['joint_reduction_'+k]=float(100*(1-a[k][both].mean()/b[k][both].mean())) if both.any() and b[k][both].mean()>0 else None
            paired.append(row)
    draws=np.random.default_rng(cfg['bootstrap_seed']).integers(0,len(seeds),size=(cfg['bootstrap_replicates'],len(seeds)))
    for name,ms in [('joint',masks),('all',[np.ones(len(seeds),bool)]*len(masks))]:
        for row,(est,lo,hi) in zip(paired,cost_intervals(differences,ms,draws)):
            row[name+'_difference_pp']=est
            row[name+'_low']=lo
            row[name+'_high']=hi
    return summary,paired

def csv_write(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def collected(folder,follow):
    if not follow:
        yield from unpack(folder)
        return
    import time, lzma
    # A new file is only started when its predecessor has closed.
    files={};worlds={}
    for k in range(0,64,8):
        path=folder/f'worlds_{k+1:02d}_{k+8:02d}.jsonl.xz'
        successor=folder/(f'worlds_{k+9:02d}_{k+16:02d}.jsonl.xz' if k<56 else 'manifest.json')
        while not successor.exists(): time.sleep(2)
        files[path.name]=sha(path.read_bytes())
        with lzma.open(path,'rb') as fp:
            for _ in range(8):
                data=[fp.readline() for j in range(20)]
                meta,*records,times=map(json.loads,data)
                worlds[str(meta['seed'])]=sha(b''.join(data))
                yield meta,records,times
            check(not fp.read(),'Trailing archive data')
        print('Analyzed worlds',k+8,flush=True)
    files['execution.json']=sha((folder/'execution.json').read_bytes())
    check(json.loads((folder/'manifest.json').read_bytes())==dict(files=files,worlds=worlds),'Archive mismatch')

def analyze(folder,out,follow=False):
    cfg=json.loads((HERE/'protocol.json').read_bytes())
    check(encoded(cfg)==encoded(protocol()),'Lock mismatch')
    old=json.loads((ROOT/'novelty/calibration_stopping/protocol_frozen.json').read_bytes())
    for k,v in cfg['source_sha256'].items():
        if not k.startswith('comparison/'):
            check(old['source_hashes'][k]==v,'Upstream changed '+k)
    for k,budget in old['selected_budgets'].items():
        check(cfg['fixed_budgets'][k.split(':')[1]]==budget,'Original fixed budget mismatch')
    check(not set(cfg['confirmation_seeds']) & set(old['config']['confirmation_seeds']+old['config']['development_seeds']),'Old world overlap')
    allrows=[];times=[];features=set()
    for meta,records,res in collected(folder,follow):
        features.add(meta['feature_hash'])
        allrows.extend(record_row(meta,r,cfg) for r in records)
        times.append(dict(seed=meta['seed'],**res))
    exe=json.loads((folder/'execution.json').read_bytes())
    check(exe['protocol_sha256']==sha((HERE/'protocol.json').read_bytes()),'Execution mismatch')
    check(len(features)==len(cfg['confirmation_seeds']),'Duplicated worlds')
    summary,paired=contrasts(allrows,cfg)
    allrows.sort(key=lambda r:(r['seed'],r['task'],r['radius'],r['policy']))
    out.mkdir(parents=True,exist_ok=False)
    for name,data in [('requests',allrows),('world_times',times),('cells',summary),('contrasts',paired)]:
        csv_write(out/(name+'.csv'),data)
    audit=dict(worlds=len(features),requests=len(allrows),returns=sum(r['success'] for r in allrows),
        certificate_misses=sum(r['miss'] for r in allrows),driver_wall_seconds=exe['elapsed'],
        world_cpu_seconds=sum(t['cpu'] for t in times),policy_cpu_seconds=sum(r['cpu'] for r in allrows),
        first_rule_paths_checked=sum(r['policy']=='first' for r in allrows),
        world_archive_sha256=sha((folder/'manifest.json').read_bytes()),protocol_sha256=exe['protocol_sha256'],
        science_sha256=sha(encoded([r['science_sha256'] for r in allrows])),
        code={n:sha((HERE/n).read_bytes()) for n in ('analyse.py','archive.py')})
    (out/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
    print(audit)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('records',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--follow',action='store_true')
    a=p.parse_args()
    analyze(a.records,a.output,a.follow)
