"""Run all six external algorithms anew, then compare ordered purchases and outputs."""
import argparse
import json
import time
from acquire import core, np, Path, protocol, threadpool_limits, PILOT, CAPS, encoded
from report import EXTERNAL, ARCHIVES, PROJ, stored, verify_inputs, require, digest, same
from run import observer, methods
from ppat_pilot import memoized_ppat
from solver_run import alternate


def compare(store,values,record):
    got = []
    for event in store.ledger:
        client = event['client']
        if event['operation']=='gold':
            require(event['ids']==event['new_ids'],'Duplicate gold')
            got.append([client,0,event['ids'],event['labels']])
        else:
            require(event['operation']=='tool' and not any(event['repeats']),'Unexpected action')
            got.append([client,event['source']+1,event['ids'],event['outcomes']])
    if record['method']=='ppat_minimal':
        for i in range(8):
            for s,key in enumerate(('gold_receipts','family_receipts')):
                stream = [[j,u] for c,a,ids,v in got if (c,a)==(i,s)
                          for j,u in zip(ids,v,strict=True)]
                require(stream==record[key][i], 'Pilot sensitivity purchase mismatch')
    else:
        require(record['receipts']==got,'Ordered purchases differ')
    require(values==record['client_estimates'] and same(record['cost'],store.total_cost),
            'Estimate or charges differ')
    return digest(encoded([got,values]))


def rerun(seed, cfg):
    X,p,menu,y,h,meta = core.make_world(seed,cfg)
    stores = {(m,b):core.PaidEvidenceStore(menu,X,y,h[0],seed=seed)
              for b in CAPS for m in EXTERNAL}
    values = {key:[] for key in stores}
    for i,x in enumerate(X):
        # Each request buys its inputs from a separate store before calling
        # the deterministic common kernel. An unequal kernel input raises.
        ppat = memoized_ppat()
        methods_by_name = dict(multippi=methods.multippi, amppi=methods.amppi,
                               ppat=ppat, ppat_minimal=ppat, validated=alternate.multippi)
        costs = np.r_[menu.gold_prices[i],menu.prices[i]]
        perm = np.random.default_rng([seed,i,762511]).permutation(len(x))
        for (name,b),store in stores.items():
            budget = b*len(x)*costs[0]
            buy = observer(store,i,budget)
            if name=='gold_srs':
                value = buy(perm[:int(np.floor(budget/costs[0]+1e-9))],[0])[:,0].mean()
            else:
                prices = costs[:2] if name=='ppat_minimal' else costs
                value,_ = methods_by_name[name](x,buy,prices,budget,perm[:PILOT],[seed,i,762512])
            values[name,b].append(float(value))
    return meta,stores,values,p


def main(output):
    threadpool_limits(limits=1)
    verify_inputs()
    cfg = protocol()
    sources = [iter(stored(PROJ/name)) for name in ARCHIVES]
    t0 = time.process_time()
    with output.open('xb') as receipt:
        for seed in cfg['confirmation_seeds']:
            meta,stores,values,p = rerun(seed,cfg)
            # Records first become available to the comparison after acquisition.
            groups = [json.loads(next(stream)) for stream in sources]
            ids = {}
            for group in groups:
                require(group['seed']==seed and group['feature_hash']==meta['feature_hash']
                        and group['menu_sha256']==meta['menu_sha256'],'World changed')
                for arm in group['arms']:
                    key = arm['method'],arm['fraction']
                    require(float(p @ values[key])==arm['estimate'],'Aggregate mismatch')
                    ids['%s_%g'%key] = compare(stores[key],values[key],arm)
            require(len(ids)==len(stores)==12,'Missing candidate')
            receipt.write(encoded(dict(seed=seed,matched=ids))+b'\n')
            receipt.flush()
            print(seed,round(time.process_time()-t0,2),flush=True)
        require(all(next(stream,None) is None for stream in sources),'Extra record')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
