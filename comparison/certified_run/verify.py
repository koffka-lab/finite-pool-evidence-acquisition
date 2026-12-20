"""Reconcile paid events and reconstruct confidence supports and returned estimates.

Uses saved purchases. No acquisition policy, planner or supplier action is run.
"""
from experiment import HERE, core, np, json, argparse, Path, sha, encoded, time, gzip
from archive import unpack
from analyse import check, tariff_equal
from scipy.special import logsumexp

def verify_world(meta,records,cfg):
    seed=meta['seed']
    X,p,menu,labels,truths,world=core.make_world(seed,cfg)
    for k,v in world.items(): check(encoded(meta[k])==encoded(v),'World mismatch '+k)
    tasks={'coarse':menu.coarse,'fine':np.eye(menu.K)}
    targets={t:sum(w/len(x)*C[:,y]@x for x,y,w in zip(X,labels,p)) for t,C in tasks.items()}
    for t,v in targets.items(): check(meta['target_hashes'][t]==core.array_hash(v),'Target mismatch')
    counts=dict(requests=0,events=0,charged_gold=0,weak_calls=0,returns=0,misses=0,
                true_channel_exclusions=0,max_moment_discrepancy=0.)
    for r in records:
        counts['requests']+=1
        C=tasks[r['task']]
        gold=[{} for _ in X]
        audits=[[] for _ in X]
        paid=np.zeros(len(X))
        production={}
        call=0
        repeats=np.zeros((len(X),menu.n_sources,len(X[0])),int)
        last=None
        audit_n=0
        for event in r['ledger']:
            counts['events']+=1
            op=event['operation']
            if op=='retain_terminal_gold':
                check(event['price']==0 and r['success'],'Invalid retention')
                continue
            i=event['client']
            ids=event['ids']
            check(len(ids)==len(set(ids)) and 0<=min(ids) and max(ids)<len(X[i]),'Invalid IDs')
            if op=='gold':
                y=event['labels'];source=-1
                check(labels[i][ids].tolist()==y,'Wrong gold')
                new=[j for j in ids if j not in gold[i]]
                check(event['new_ids']==new and tariff_equal(event['price'],len(new)*menu.gold_prices[i]),'Gold tariff')
                counts['charged_gold']+=len(new)
            else:
                check(op=='tool','Unknown operation')
                y=event['outcomes'];source=event['source']
                check(event['call_ids']==list(range(call,call+len(ids))),'Call order')
                check(tariff_equal(event['price'],len(ids)*menu.prices[i,source]),'Tool tariff')
                if len(ids)==1:
                    check(event['repeats']==[repeats[i,source,ids[0]]],'Repeat')
                    repeats[i,source,ids[0]]+=1
                else:
                    check(event['repeats']==repeats[i,source,ids].tolist(),'Repeats')
                    repeats[i,source,ids]+=1
                call+=len(ids)
                counts['weak_calls']+=len(ids)
            if event['phase']=='audit':
                check(not production and len(ids)==1,'Late or invalid audit')
                paid[i]+=event['price']
                if op=='gold':
                    gold[i][ids[0]]=y[0]
                    last=(i,ids[0])
                else:
                    check(last==(i,ids[0]),'Unmatched audit gold')
                    selected=r['audits'][audit_n]
                    check((selected['case'],selected['client'],selected['source'])==(ids[0],i,source),'Audit identity')
                    audits[i].append((source,gold[i][ids[0]],y[0]))
                    audit_n+=1;last=None
            else:
                check(event['phase']=='committed_production' and i not in production,'Production phase')
                check(not (set(gold[i]) & set(ids)),'Production reused calibration case')
                production[i]=(ids,y)
                plan=r['local_plans'][i]
                check(source==plan['source'] and len(ids)==plan['n'] and tariff_equal(plan['cost'],event['price']),'Production contract')
        check(audit_n==len(r['audits']) and last is None,'Audit accounting')
        check(len(production)==len(X)*r['success'],'Number of production streams')
        estimate=np.zeros_like(targets[r['task']])
        excluded=False
        for i,x in enumerate(X):
            n=len(audits[i])
            check(n<=cfg['audit_cap_per_client_epoch'] and
                  paid[i]<=cfg['audit_share']*.25*len(x)*menu.gold_prices[i]+1e-8,'Client calibration limit')
            if n:
                loglik=np.log(np.array([[kern[a][u,y] for kern in menu.kernels[i]]
                                        for a,y,u in audits[i]])).cumsum(axis=0)
                log_e=logsumexp(loglik,axis=1,keepdims=True)-np.log(menu.n_hypotheses)-loglik
                support=np.flatnonzero(log_e.max(axis=0)<np.log(len(X)*cfg['epochs']/cfg['channel_delta'])).tolist()
            else:
                support=list(range(menu.n_hypotheses))
            check(r['supports'][i]==[support]*menu.n_sources,'Confidence reconstruction failed')
            excluded |= int(truths[0][i]) not in support
            if not r['success']: continue
            ids,y=production[i]
            if gold[i]:
                anchor=list(gold[i])
                estimate+=p[i]/len(x)*C[:,list(gold[i].values())]@x[anchor]
            D=np.array(r['local_plans'][i]['D'])
            estimate+=p[i]*((len(x)-len(gold[i]))/len(x))/len(ids)*D[:,y]@x[ids]
        counts['true_channel_exclusions']+=int(excluded)
        if r['success']:
            discrepancy=float(np.linalg.norm(estimate-np.asarray(r['moment'])))
            error=float(np.linalg.norm(estimate-targets[r['task']]))
            check(discrepancy<1e-10 and abs(error-r['actual_error'])<1e-10,'Moment reconstruction failed')
            counts['max_moment_discrepancy']=max(discrepancy,counts['max_moment_discrepancy'])
            counts['returns']+=1
            counts['misses']+=int(error>r['radius']+1e-10)
    return counts

def verify(folder,out,raw=None):
    cfg=json.loads((HERE/'protocol.json').read_bytes())
    members={}
    def read():
        if not raw:
            yield from unpack(folder)
            return
        for seed in cfg['confirmation_seeds']:
            p=raw/f'{seed}.jsonl.gz'
            while not p.exists(): time.sleep(2)
            b=gzip.decompress(p.read_bytes())
            members[str(seed)]=sha(b)
            meta,*recs,clocks=map(json.loads,b.splitlines())
            yield meta,recs,clocks
        while not (folder/'manifest.json').exists(): time.sleep(2)
        check(members==json.loads((folder/'manifest.json').read_bytes())['worlds'],'World digests differ')
    rows={}
    for meta,recs,_ in read():
        check(len(recs)==18,'Incomplete world')
        rows[meta['seed']]=verify_world(meta,recs,cfg)
        if len(rows)%8==0: print('Validated worlds',len(rows),flush=True)
    check(sorted(rows)==cfg['confirmation_seeds'],'Unexpected seeds')
    totals={k:(max if k.startswith('max_') else sum)(x[k] for x in rows.values()) for k in next(iter(rows.values()))}
    with out.open('x') as f:
        json.dump(dict(totals=totals,worlds=rows,verifier_sha256=sha(Path(__file__).read_bytes()),
                  archive_sha256=sha((folder/'manifest.json').read_bytes())),f,indent=2,sort_keys=True)
    print(totals)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('records',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--follow-raw',type=Path)
    a=p.parse_args()
    verify(a.records,a.output,a.follow_raw)
