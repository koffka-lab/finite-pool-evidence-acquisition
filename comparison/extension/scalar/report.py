"""Reconcile paid ledgers and compute paired hard-budget contrasts by synthetic world."""
import argparse
import csv
import json
import sys
from acquire import (CAPS, HERE, CMP, Path, protocol, np, threadpool_limits, LOCK)
from pack import digest, unpack

PROJ = CMP / 'projection'
sys.path.insert(0,str(PROJ))
from analyze import paired_intervals, stored, write_rows
from audit import purchased, freeze, minimal_design, dual_design
from sensitivity import verify as verify_minimal

EXTERNAL = ('gold_srs','multippi','amppi','ppat','ppat_minimal','validated')
COMPARATORS = EXTERNAL + ('dictionary',)
METHODS = ('capped','local','pooled') + COMPARATORS
ARCHIVES = ('records','pilot_records','solver_records')
DRAWS, BOOT_SEED = 20000, 731221217


def require(value, why):
    if not value:
        raise ValueError(why)


def verify_inputs():
    require(json.loads(LOCK.read_bytes()) == protocol(), 'Core protocol')
    audit = json.loads((PROJ/'response_audit.json').read_bytes())
    for archive, design, lock in zip(ARCHIVES, (freeze, minimal_design, dual_design),
            ('protocol.json','pilot_protocol.json','solver_protocol.json'), strict=True):
        raw = (PROJ/archive/'manifest.json').read_bytes()
        require(digest(raw) == audit['input_manifests'][archive], 'Changed archive')
        locked = (PROJ/lock).read_bytes()
        require(digest(locked) == json.loads(raw)['protocol_sha256'] and
                json.loads(locked) == design(), 'Source or protocol differs')


def same(x,y):
    return np.allclose(x,y,atol=1e-7,rtol=0)


def check_actions(receipts, costs):
    paid = np.zeros((8,5),int)
    known = np.zeros((8,1024),bool)
    repeats = np.zeros((8,4,1024),int)
    for i,s,ids,raw,tag,bill in receipts:
        require(0 <= i < 8 and -1 <= s < 4 and len(set(ids)) == len(ids) == len(raw)
                and 0 <= min(ids) <= max(ids) < 1024 and
                0 <= min(raw) <= max(raw) < (4 if s == 0 else 12), 'Invalid action')
        if s == -1:
            require([j for j in ids if not known[i,j]] == tag, 'Gold re-billing')
            known[i,ids] = True
        else:
            require(np.array_equal(repeats[i,s,ids],tag), 'Wrong weak repeat')
            repeats[i,s,ids] += 1
        paid[i,s+1] += len(tag)
        require(abs(len(tag)*costs[i,s+1] - bill) < 1e-8, 'Charge mismatch')
    return paid


def outcome(w, b, method, est, counts, bills, costs):
    expected = (counts*costs).sum(1)
    require(same(bills, expected), 'Recount differs')
    fractions = expected / (1024*costs[:,0])
    bill = float(expected.sum())
    require(method == 'pooled' or max(fractions) <= b + 1e-12, 'Local overspend')
    require(bill <= b*w['census'] + 1e-7, 'Global overspend')
    require(est is None or np.isfinite(est), 'Nonfinite estimate')
    return dict(seed=w['seed'], cap=b, method=method, returned=int(est is not None),
                estimate=est, truth=w['truth'], abs_error=None if est is None else abs(est-w['truth']),
                tariff=bill, census=w['census'], spent_pct=100*bill/w['census'],
                max_client_pct=float(100*max(fractions)), gold=int(counts[:,0].sum()),
                weak=int(counts[:,1:].sum()))


def check_matrix(w, arm, costs):
    a,b = arm['adaptive'],arm['cap']
    limit = b*1024*costs[:,0]
    audits = check_actions(a['audits'],costs)
    spent = (audits*costs).sum(1)
    require(same(spent, a['audit_costs']) and np.all(spent <= .20*limit + 1e-8)
            and a['n_audits'] == audits[:,1:].sum() and max(audits[:,1:].sum(1)) <= 64,
            'Calibration cap')
    n = np.array([r['n'] for r in a['plans']])
    price = np.array([costs[i,r['source']+1] for i,r in enumerate(a['plans'])])
    quote = spent + n*price
    require(a['local_return'] == bool(np.all(quote <= limit+1e-8)) and
            a['pooled_return'] == bool(quote.sum() <= limit.sum()+1e-8) and
            a['radius'] <= .10+1e-10, 'Certification gate')
    clipped = np.array(a['local_n'])
    require(np.all((clipped>0) & (clipped<=n) & (spent+clipped*price<=limit+1e-8)) and
            np.all((clipped==n) | (spent+(clipped+1)*price>limit-1e-8)), 'Truncation')
    for name in ('pooled','capped','local'):
        branch = a['pooled' if name == 'pooled' else 'capped']
        ok = name == 'capped' or a[name+'_return']
        if not ok:
            if name == 'pooled':
                require(not branch['production'] and branch['estimate'] is None and
                        same(branch['costs'],spent), 'Production after abstention')
            yield outcome(w,b,name,None,audits,spent,costs)
            continue
        actual = branch['production']
        plan = clipped if name == 'capped' else n
        require(len(actual)==8 and all(r[0]==i and len(r[2])==plan[i] and
                r[1]==a['plans'][i]['source'] for i,r in enumerate(actual)), 'Production plan')
        paid = check_actions(a['audits']+actual,costs)
        require(same(spent+price*plan,branch['costs']) and branch['estimate'] is not None,
                'Committed bill mismatch')
        yield outcome(w,b,name,branch['estimate'],paid,branch['costs'],costs)
    d = arm['dictionary']
    counts = check_actions(d['receipts'],costs)
    require((counts[:,0] == 32).all() and (counts[:,1] == int(1024*40*b)-32*40).all()
            and not counts[:,2:].any(), 'Fixed-pilot allowance')
    yield outcome(w,b,'dictionary',d['estimate'],counts,d['costs'],costs)


def collect(path):
    verify_inputs()
    with (PROJ/'analysis/worlds.csv').open() as f:
        historical = {int(r['seed']):r for r in csv.DictReader(f) if r['method']=='adaptive'}
    saved = (stored(PROJ/d) for d in ARCHIVES)
    rows = []
    for w,*records in zip(unpack(path),*saved,strict=True):
        seed = w['seed']
        costs = np.outer(w['gold_prices'],np.array([40,1,4,12,24])/40)
        require(same(costs[:,0].sum()*1024,w['census']), 'Census')
        groups = list(map(json.loads,records))
        for data in groups:
            require(all(data[k]==w[k] for k in ('seed','feature_hash','menu_sha256')), 'Pairing')
        require(groups[0]['target_hash']==w['target_hash'] and groups[0]['truth']==w['truth'],
                'Different scalar target')
        for arm in w['arms']:
            rows.extend(check_matrix(w,arm,costs))
            if arm['cap']==.25:
                rerun = arm['adaptive']['pooled']
                ref = historical[seed]
                require(rerun['estimate']==float(ref['estimate']) and
                        same(sum(rerun['costs']),float(ref['cost'])), 'Historical 25% mismatch')
        raw = [r for data in groups for r in data['arms']]
        for r in raw:
            name,b = r['method'],r['fraction']
            if name=='ppat_minimal':
                common, = [a for a in raw if a['method']=='ppat' and a['fraction']==b]
                verify_minimal(r,common,seed)
            counts = (purchased(r)>=0).sum(1)
            bills = (costs*counts).sum(1)
            require(r['seed']==seed and same(bills.sum(),r['cost']) and
                    same(r['census'],w['census']) and
                    abs(np.mean(r['client_estimates'])-r['estimate'])<1e-12,'Archive mismatch')
            rows.append(outcome(w,b,name,r['estimate'],counts,bills,costs))
        require(len(raw)==12, 'External coverage')
    expected = [(seed,cap,m) for seed in protocol()['confirmation_seeds'] for cap in CAPS
                            for m in sorted(METHODS)]
    rows.sort(key=lambda r:(r['seed'],r['cap'],r['method']))
    require([(r['seed'],r['cap'],r['method']) for r in rows] == expected,'Coverage')
    return rows


def summary(rows):
    cells, contrasts = [], []
    for b in CAPS:
        for m in METHODS:
            cell = [r for r in rows if r['cap']==b and r['method']==m]
            error = np.array([r['abs_error'] for r in cell if r['returned']])
            cells.append(dict(cap=b,method=m,n=len(cell),returns=len(error),
                spent_pct=np.mean([r['spent_pct'] for r in cell]),
                max_client_pct=max(r['max_client_pct'] for r in cell),
                gold=np.mean([r['gold'] for r in cell]),weak=np.mean([r['weak'] for r in cell]),
                mae=error.mean() if len(error) else None,
                rmse=np.sqrt(np.mean(error**2)) if len(error) else None))
    lookup = {(r['seed'],r['cap'],r['method']):r for r in rows}
    seeds = sorted(set(r['seed'] for r in rows))
    def errors(b,m):
        return np.array([lookup[s,b,m]['abs_error'] for s in seeds],dtype=float)
    # Whole-world paired draws, common across both budgets and all seven controls.
    family = [(b,m) for b in CAPS for m in COMPARATORS]
    sample = np.column_stack([errors(b,m)-errors(b,'capped') for b,m in family])
    require(np.isfinite(sample).all(), 'Incomplete point comparison')
    diff, intervals = paired_intervals(sample,DRAWS,BOOT_SEED)
    for j,(b,m) in enumerate(family):
        contrasts.append(dict(cap=b,comparator=m,reference='capped',pairs=len(seeds),
                mae_difference=diff[j],simultaneous_low=intervals[j,0],
                simultaneous_high=intervals[j,1],comparator_better=int((sample[:,j]<0).sum())))
    # Separate diagnostics for the two certificate gates. Resample the whole
    # world, including its return status. Sparse or constant cells get no CI.
    family = [(b,m,ref) for b in CAPS for ref in ('local','pooled') for m in COMPARATORS]
    delta = np.column_stack([errors(b,m)-errors(b,ref) for b,m,ref in family])
    n = len(seeds)
    ix = np.random.default_rng(BOOT_SEED).integers(0,n,size=(DRAWS,n))
    weights = np.zeros((DRAWS,n))
    np.add.at(weights,(np.arange(DRAWS)[:,None], ix),1)
    valid = np.isfinite(delta)
    nn = valid.sum(0)
    den = weights @ valid
    point = np.nansum(delta,axis=0)/np.maximum(1,nn)
    boot = (weights @ np.nan_to_num(delta))/np.maximum(1,den)
    sd = boot.std(axis=0,ddof=1)
    active = (nn>=2) & (den.min(0)>0) & (sd>1e-14)
    if active.any():
        z = (boot[:,active]-point[active])/sd[active]
        q = np.quantile(np.abs(z).max(axis=1),.95)
    joint = []
    for j,(b,m,ref) in enumerate(family):
        joint.append(dict(cap=b,comparator=m,reference=ref,pairs=nn[j],
            mae_difference=point[j] if nn[j] else None,
            simultaneous_low=point[j]-q*sd[j] if active[j] else None,
            simultaneous_high=point[j]+q*sd[j] if active[j] else None,
            comparator_better=int((delta[:,j]<0).sum())))
    return cells,contrasts,joint


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--records',type=Path,default=HERE/'receipts.jsonl.xz')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    threadpool_limits(limits=1)
    rows = collect(args.records)
    cells,contrasts,joint = summary(rows)
    args.output.mkdir(exist_ok=False,parents=True)
    for key,table in [('worlds',rows),('outcomes',cells),('contrasts',contrasts),('conditional',joint)]:
        write_rows(args.output/f'{key}.csv',table)
    print((args.output/'outcomes.csv').read_text(), (args.output/'contrasts.csv').read_text())
