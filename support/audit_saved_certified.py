"""Post-freeze independent replay of existing certified scientific records."""
import argparse,copy,gzip,hashlib,json,math,sys
from pathlib import Path
import numpy as np

def audit(root,source,output):
    sys.path.insert(0,str(root))
    from certified_core import make_world,array_hash
    from run_certified_study import hashes
    cfg=json.loads((source/'config.json').read_text())
    lock=json.loads((root/'protocol_frozen.json').read_text())
    assert hashes(root)==lock['source_sha256']
    checks={'worlds':0,'records':0,'fresh_moments':0,'retained_moments':0,'failed_certifications':0,
            'gold_events':0,'tool_events':0,'production_streams':0}
    max_moment_residual=max_variance_residual=max_radius_residual=0.
    paths=sorted((source/'worlds').glob('world_*.jsonl*'))
    assert len(paths)==32, 'Expected all 32 saved worlds'
    projected_events=0
    for path in paths:
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt') as f:records=[json.loads(line) for line in f]
        meta=records.pop(0);seed=meta['seed']
        X,p,menu,labels,truths,freshmeta=make_world(seed,cfg)
        assert meta['feature_hash']==freshmeta['feature_hash'] and meta['target_labels_hash']==freshmeta['target_labels_hash']
        checks['worlds']+=1;states={}
        for r in records:
            key=r['task'],r['epsilon'],r['policy']
            state=states.setdefault(key,{'known':[{} for _ in range(8)],'gold_cost':0.,'tool_cost':0.,
                                         'tools':0,'repeats':{},'calls':set(),'previous':None})
            known=state['known'];pending=[{} for _ in range(8)]
            C=menu.coarse if r['task']=='coarse' else np.eye(menu.K)
            events=r['ledger'];checks['records']+=1
            query_cpu=0.;logical=0
            for e in events:
                event_public={k:v for k,v in e.items() if k not in ('serialized_bytes','cpu_seconds','wall_seconds')}
                event_bytes=len(json.dumps(event_public,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
                if 'serialized_bytes' in e:
                    assert event_bytes==e['serialized_bytes']
                    query_cpu+=e['cpu_seconds']
                else:
                    projected_events+=1
                logical+=event_bytes
                if e['operation']=='gold':
                    i=e['client'];checks['gold_events']+=1
                    new=[j for j in e['ids'] if j not in known[i] and j not in pending[i]]
                    assert new==e['new_ids']
                    assert abs(e['price']-len(new)*menu.gold_prices[i])<1e-9
                    state['gold_cost']+=e['price']
                    destination=known[i] if e['retain_immediately'] else pending[i]
                    for j,y in zip(e['ids'],e['labels']):
                        if j in known[i]:assert known[i][j]==y
                        destination[j]=y
                elif e['operation']=='tool':
                    i,a=e['client'],e['source'];checks['tool_events']+=1
                    assert len(e['ids'])==len(set(e['ids']))==e['fresh_count']
                    assert abs(e['price']-len(e['ids'])*menu.prices[i,a])<1e-9
                    state['tool_cost']+=e['price'];state['tools']+=e['fresh_count']
                    for j,rep,call in zip(e['ids'],e['repeats'],e['call_ids']):
                        q=(r['epoch'],i,a,j)
                        assert rep==state['repeats'].get(q,0) and call not in state['calls']
                        state['repeats'][q]=rep+1;state['calls'].add(call)
                else:
                    assert e['operation']=='retain_terminal_gold' and e['price']==0
                    assert e['counts']==[len(v) for v in pending]
            assert query_cpu<=r['cpu_seconds']+1e-6 and logical==r['logical_payload_bytes']
            assert abs(state['gold_cost']+state['tool_cost']-r['total_cost'])<1e-7
            assert r['total_cost']<=r['cumulative_cap']+1e-7
            moment=np.zeros((len(C),X[0].shape[1]));V=0.;bias=0.
            if r['action']=='retain':
                checks['retained_moments']+=1
                assert not events and r['incremental_cost']==0 and r['logical_payload_bytes']==0
                assert r['moment']==state['previous']['moment'] and r['radius']==state['previous']['radius']
            else:
                for i,plan in enumerate(r['local_plans']):
                    N=len(X[i]);U=np.array([j for j in range(N) if j not in known[i]],int);M=len(U);alpha=M/N
                    if known[i]:
                        ids=np.array(sorted(known[i]));ys=np.array([known[i][int(j)] for j in ids])
                        moment+=p[i]/N*C[:,ys]@X[i][ids]
                    if not M:continue
                    meanx2=float(np.mean(np.sum(X[i][U]**2,axis=1)));scale=(p[i]*alpha)**2*meanx2
                    B=float(np.linalg.norm(X[i][U],axis=1).max())
                    def vbound(n,m,w):return scale*((M-n)/(n*(M-1))*m+w/n) if M>1 else scale*w/n
                    selected=[e for e in events if e.get('client')==i and e.get('phase','').startswith('committed_')]
                    index_seed=seed+round(r['epsilon']*10000)+(0 if r['task']=='coarse' else 100000)
                    def verify_ids(ids,n,salt):
                        expected=np.random.default_rng(np.random.SeedSequence([index_seed,r['epoch'],i,salt,640229])).choice(U,n,replace=False)
                        assert np.array_equal(ids,expected);checks['production_streams']+=1
                    if plan['kind']=='single':
                        a,n=plan['source'],plan['n'];D=np.array(plan['D'])
                        if a<0:between,within,defect=1.,0.,0.
                        else:
                            mus=np.array([D@menu.kernels[i][h][a] for h in plan['support']])
                            mu2=np.sum(mus*mus,axis=1)
                            second=np.array([np.sum(D*D,axis=0)@menu.kernels[i][h][a] for h in plan['support']])
                            between=float(mu2.max())+1e-12;within=float(np.maximum(0.,second-mu2).max())+1e-12
                            defect=float(np.linalg.norm(mus-C[None],axis=1).max())+1e-12
                        localv=vbound(n,between,within);V+=localv;bias+=p[i]*alpha*B*defect
                        max_variance_residual=max(max_variance_residual,abs(localv-plan['variance']))
                        if r['success']:
                            assert len(selected)==1
                            event=selected[0];ids=np.array(event['ids']);outs=np.array(event['labels' if a<0 else 'outcomes'])
                            verify_ids(ids,n,a+1)
                            moment+=p[i]*alpha/n*D[:,outs]@X[i][ids]
                    else:
                        S,lam,counts=plan['source'],np.array(plan['lambda']),plan['counts'];Ds=list(map(np.array,plan['D']))
                        sup=plan['support'];mus=[];noises=[]
                        for a,D in zip(S,Ds):
                            mu=np.array([D@menu.kernels[i][h][a] for h in sup]);mu2=np.sum(mu*mu,axis=1)
                            sec=np.array([np.sum(D*D,axis=0)@menu.kernels[i][h][a] for h in sup])
                            mus.append(mu);noises.append(np.maximum(0.,sec-mu2))
                        residual=C[None]-sum(l*mu for l,mu in zip(lam,mus))
                        m0=float(np.sum(residual**2,axis=1).max())+1e-12
                        w0=float(sum(l*l*w for l,w in zip(lam,noises)).max())+1e-12
                        localv=vbound(counts[0],m0,w0)
                        for n,l,mu,w in zip(counts[1:],lam,mus,noises):
                            localv+=vbound(n,l*l*(np.sum(mu*mu,axis=1).max()+1e-12),l*l*(w.max()+1e-12))
                        V+=localv;max_variance_residual=max(max_variance_residual,abs(localv-plan['variance']))
                        if r['success']:
                            gold=[e for e in selected if e['phase']=='committed_rectifier_gold'][0]
                            ids=np.array(gold['ids']);yy=np.array(gold['labels']);value=C[:,yy].copy()
                            verify_ids(ids,counts[0],30)
                            for a,l,D in zip(S,lam,Ds):
                                event=[e for e in selected if e['phase']=='committed_rectifier_paired_proxy' and e['source']==a][0]
                                assert event['ids']==gold['ids'];value-=l*D[:,event['outcomes']]
                            moment+=p[i]*alpha/counts[0]*value@X[i][ids]
                            for a,l,D,n in zip(S,lam,Ds,counts[1:]):
                                event=[e for e in selected if e['phase']=='committed_rectifier_proxy_only' and e['source']==a][0]
                                ids=np.array(event['ids']);verify_ids(ids,n,a+40)
                                moment+=p[i]*alpha*l/n*D[:,event['outcomes']]@X[i][ids]
                rr=bias+math.sqrt(V/r['delta_m'])
                max_radius_residual=max(max_radius_residual,abs(rr-r['radius']))
                assert abs(rr-r['radius'])<1e-10 and abs(V-r['variance'])<1e-10
                if r['success']:
                    checks['fresh_moments']+=1
                    residual=float(np.max(abs(moment-np.array(r['moment']))));max_moment_residual=max(max_moment_residual,residual)
                    assert residual<1e-11 and r['radius']<=r['epsilon']+1e-10
                else:
                    checks['failed_certifications']+=1
                    assert not any(e.get('phase','').startswith('committed_') for e in events)
                    assert r['planned_complete_cost']>r['cumulative_cap']-1e-8 or r['radius']>r['epsilon']
            for i in range(8):known[i].update(pending[i])
            assert r['gold_count_total']==sum(len(k) for k in known)
            assert r['tool_count_total']==state['tools']
            assert abs(r['gold_cost_total']-state['gold_cost'])<1e-7 and abs(r['tool_cost_total']-state['tool_cost'])<1e-7
            if r['success']:
                truth_moment=sum(p[i]/len(X[i])*C[:,labels[i]]@X[i] for i in range(8))
                actual=float(np.linalg.norm(np.array(r['moment'])-truth_moment))
                assert abs(actual-r['actual_error'])<1e-12
                assert r['error_within_radius']==bool(actual<=r['radius']+1e-10)
                assert r['target_hash']==array_hash(truth_moment)
                state['previous']=r
        assert len(records)==108
    assert checks['records']==3456
    result={'all_pass':True,'projected_events_without_original_microtimers':projected_events,'counts':checks,'max_reconstructed_moment_residual':max_moment_residual,
        'max_recomputed_local_variance_residual':max_variance_residual,'max_recomputed_radius_residual':max_radius_residual,
        'frozen_sources_unchanged':True,
        'scope':'Independent reconstruction from paid ledgers and regenerated authenticated public features; no new evidence query, fit, selection or confirmation world.'}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit(a.root,a.input,a.output)
