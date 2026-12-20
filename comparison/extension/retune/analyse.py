"""Audit the acquisition records, reconstruct selection, and estimate paired contrasts."""
from acquire import (D, EPS, CAP, HERE, PARENT, Path, fingerprint, check, json, csv,
                     gzip, argparse, np, csv_bytes, validate_design, write_json, world)
from analyse_matrix import audit, intervals
from itertools import product
import io


def read_stage(folder, stage, choices, cpu):
    raw = gzip.decompress((folder/(stage+'.csv.gz')).read_bytes())
    check(fingerprint(raw)==cpu[stage]['csv_sha256'], 'Acquisition digest mismatch')
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    cfg = json.loads(PARENT.read_text())
    dev = stage=='development'
    keys = D['candidate_limits'] if dev else D['policies']
    indexed, target = {}, {}
    for r in rows:
        t, seed = r['task'], int(r['seed'])
        fixed = None if not r['limit'] else int(r['limit'])
        key = fixed if dev else r['rule']
        expected = fixed if dev else {'adaptive':None,'selected':choices[t],'fixed64':64}[key]
        check(r['stage']==stage and r['policy']==('adaptive' if fixed is None else 'fixed')
              and fixed==expected and (not dev or r['rule']=='candidate'), 'Mislabeled policy')
        check(float(r['radius'])==EPS and float(r['cap'])==CAP, 'Wrong request')
        cfg['fixed_budgets'][f'{EPS:.2f}']=fixed
        audit(r,cfg)
        idx = seed, t, key
        check(idx not in indexed, 'Duplicate request')
        indexed[idx] = r
        digest = r['target_sha256']
        check(target.setdefault((seed,t),digest)==digest, 'Changed target')
    check(set(indexed)==set(product(D[stage],D['tasks'],keys)) and
          len(indexed)==cpu[stage]['requests'], 'Incomplete Cartesian grid')
    check(len(set(target.values()))==len(target), 'Repeated population target')
    return indexed, rows


def cell(data, stage, t, arm):
    block = [data[s,t,arm] for s in D[stage]]
    def values(name):
        return np.array([float(r[name]) for r in block if r[name]!=''])
    return dict(task=t, rule=block[0]['rule'], limit=block[0]['limit'],
        worlds=len(block), returns=int(values('success').sum()),
        misses=int(values('miss').sum()), exclusions=int(values('true_exclusions').sum()),
        mean_tariff_pct=values('tariff_pct').mean(),
        mean_audit_pct=values('audit_tariff_pct').mean(),
        mean_production_pct=values('production_tariff_pct').mean(),
        mean_audits=values('audits').mean(),
        mean_returned_error=values('error').mean() if len(values('error')) else None)


def paired(data):
    rng = np.random.default_rng(D['bootstrap_seed'])
    n = len(D['test'])
    draws = rng.integers(0,n,size=(D['bootstrap_replicates'],n))
    contrasts, diffs = [], []
    for t in D['tasks']:
        for first,second in D['comparisons']:
            def col(arm,name):
                return np.array([float(data[s,t,arm][name]) for s in D['test']])
            x,y = col(first,'tariff_pct'),col(second,'tariff_pct')
            d = x-y
            diffs.append(d)
            comparisons = sum(data[s,t,first]['moment_sha256']==data[s,t,second]['moment_sha256']
                              and bool(data[s,t,first]['moment_sha256']) for s in D['test'])
            contrasts.append(dict(task=t, first=first, second=second,
                cost_pp=d.mean(), lower=None, upper=None,
                saving_pct=100*(1-y.mean()/x.mean()), same_estimate=comparisons,
                first_cheaper=int((d<-1e-10).sum()), tied=int((abs(d)<=1e-10).sum()),
                first_costlier=int((d>1e-10).sum()),
                audit_pp=(col(first,'audit_tariff_pct')-col(second,'audit_tariff_pct')).mean(),
                production_pp=(col(first,'production_tariff_pct')-col(second,'production_tariff_pct')).mean()))
    # Compute directly on the sampled worlds. Independently cross-check the
    # same family using the matrix analysis's multinomial frequency method.
    boots = np.stack([d[draws].mean(1) for d in diffs])
    se = boots.std(axis=1,ddof=1)
    use = se>1e-14
    center = np.array([d.mean() for d in diffs])
    standardized = np.abs((boots[use]-center[use,None])/se[use,None])
    q = float(np.quantile(standardized.max(axis=0),.95))
    weights = np.zeros((len(draws),n))
    np.add.at(weights,(np.arange(len(draws))[:,None],draws),1)
    reference = intervals(diffs,[np.ones(n,bool)]*len(diffs),weights)
    for i,r in enumerate(contrasts):
        if use[i]:
            r['lower'],r['upper'] = center[i]-q*se[i],center[i]+q*se[i]
            np.testing.assert_allclose([r[k] for k in ['cost_pp','lower','upper']],reference[i],
                                       atol=1e-12,rtol=0)
        else:
            check(reference[i][1:]==[None,None], 'Zero-variance contrast')
    return contrasts, dict(family_size=len(diffs), estimated_intervals=int(use.sum()),
                            critical_value=q, replicates=len(draws), seed=D['bootstrap_seed'])


def analyse(folder, direct=False):
    validate_design()
    cpu = json.loads((folder/'cpu.json').read_text())
    check(cpu['design_sha256']==fingerprint((HERE/'design.json').read_bytes()),'Design mismatch')
    dev, devrows = read_stage(folder,'development',None,cpu)
    grid = [cell(dev,'development',t,k) for t in D['tasks'] for k in D['candidate_limits']]
    # Independent selection from the aggregated development table.
    choices = {t:int(min((r for r in grid if r['task']==t),
                 key=lambda r:(-r['returns'],r['mean_tariff_pct'],int(r['limit'])))['limit'])
                 for t in D['tasks']}
    expected = dict(limits=choices,design_sha256=cpu['design_sha256'],
                    development_sha256=cpu['development']['csv_sha256'])
    check(json.loads((folder/'selection.json').read_text())==expected,'Selection mismatch')
    test, testrows = read_stage(folder,'test',choices,cpu)
    check(not {r['target_sha256'] for r in devrows}.intersection(
          {r['target_sha256'] for r in testrows}),'Population reused')
    for t in D['tasks']:
        if choices[t]==64:
            for s in D['test']:
                a,b = test[s,t,'selected'], test[s,t,'fixed64']
                check(all(a[k]==b[k] for k in a if k!='rule'),'Identical rules differ')
    cells = [cell(test,'test',t,k) for t in D['tasks'] for k in D['policies']]
    pairs, stats = paired(test)
    if direct:
        for stage,rows in [('development',devrows),('test',testrows)]:
            s=D[stage][0]
            replay,_=world((stage,s,choices,True))
            check(csv_bytes(replay)==csv_bytes([r for r in rows if int(r['seed'])==s]),
                  'Direct provider mismatch')
            print('Direct provider matched',stage,s)
    print('Verified',len(devrows),'development and',len(testrows),'test requests. Limits',choices)
    print('Bootstrap',stats)
    return {name+'.csv':csv_bytes(rows) for name,rows in
            [('development',grid),('test',cells),('contrasts',pairs)]} | {
            'bootstrap.json':(json.dumps(stats,indent=2,sort_keys=True)+'\n').encode()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records',type=Path,default=HERE/'records')
    parser.add_argument('--output',type=Path,help='Write to a new directory. Otherwise compare to results/.')
    parser.add_argument('--direct-check',action='store_true',
                        help='Also reacquire the first development and test worlds without fast caches')
    a=parser.parse_args()
    computed=analyse(a.records,a.direct_check)
    if a.output:
        a.output.mkdir(parents=True,exist_ok=False)
    for name,raw in computed.items():
        if a.output:
            (a.output/name).write_bytes(raw)
        else:
            check((HERE/'results'/name).read_bytes()==raw,'Mismatch in '+name)
            print('MATCH',name)
