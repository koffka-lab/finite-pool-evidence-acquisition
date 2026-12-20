"""Recompute all result files, check CPU records and cross-check the printed results."""
from analyse import (HERE, D, analyse, csv, gzip, json, check, np, argparse, Path)


def verify(folder, direct=False):
    for name,data in analyse(folder,direct).items():
        check((HERE/'results'/name).read_bytes()==data, 'Changed analysis: '+name)
    ref = HERE/'records'
    for stage in ('development','test'):
        f=stage+'.csv.gz'
        check(gzip.decompress((folder/f).read_bytes())==gzip.decompress((ref/f).read_bytes()),
              'Reacquisition differs in '+stage)
    check((folder/'selection.json').read_bytes()==(ref/'selection.json').read_bytes(),'Selection changed')
    cpu = json.loads((folder/'cpu.json').read_text())
    timings = list(csv.DictReader((folder/'timings.csv').read_text().splitlines()))
    for stage in ('development','test'):
        rows=[r for r in timings if r['stage']==stage]
        check([int(r['seed']) for r in rows]==D[stage], 'Timing records')
        check(sum(int(r['requests']) for r in rows)==cpu[stage]['requests'],'CPU request count')
        check(abs(sum(float(r['process_seconds']) for r in rows)
                  -cpu[stage]['sum_worker_cpu_seconds'])<1e-5,'CPU sum')
    check(cpu['blas_threads']==1 and 1<=cpu['workers']<=3,'CPU configuration')
    section = (HERE/'section.tex').read_text()
    def results(name):
        return list(csv.DictReader((HERE/'results'/(name+'.csv')).read_text().splitlines()))
    cells = results('test')
    contrasts = results('contrasts')
    choices = json.loads((ref/'selection.json').read_text())['limits']
    check(all(r['returns']==r['worlds'] and r['misses']=='0' for r in cells+results('development')),
          'Returns or misses changed')
    for task in D['tasks']:
        subset = [r for r in cells if r['task']==task]
        line = task.title()+' & '+' & '.join(f"{float(r['mean_tariff_pct']):.3f}" for r in subset)
        check(' '.join(line.split()) in ' '.join(section.split()),'Printed mean costs')
        comparison = [r for r in contrasts if r['task']==task]
        check(all(r['first_costlier']=='64' for r in comparison[:2]),'Paired direction')
        check(comparison[1]['same_estimate']=='64','Fixed-64 estimates')
        selected = next(r for r in results('development')
                        if r['task']==task and int(r['limit'])==choices[task])
        check(f"{float(selected['mean_tariff_pct']):.3f}" in section,'Development cost')
        check(f"{float(comparison[0]['saving_pct']):.2f}" in section,'Relative savings')
        for r in comparison:
            if r['lower']:
                text = f"{float(r['cost_pp']):.4f}\\ [{float(r['lower']):.4f},{float(r['upper']):.4f}]"
                check(text in section,'Printed contrast: '+text)
    with gzip.open(folder/'test.csv.gz','rt') as f:
        test = list(csv.DictReader(f))
    exclusions = [r for r in test if int(r['true_exclusions'])]
    check(len(exclusions)==3 and {r['seed'] for r in exclusions}=={'873620052'}
          and all(r['task']=='fine' for r in exclusions),'Unexpected channel exclusions')
    for key in ['error','bound']:
        check(all(f"{float(r[key]):.5f}" in section for r in exclusions),'Exclusion details')
    differences = []
    for seed in D['test']:
        a,b,c = [r for r in test if r['task']=='coarse' and int(r['seed'])==seed]
        if b['moment_sha256'] != c['moment_sha256']:
            differences.append(int(seed))
            x,y = [np.array(list(map(int,r['planned_source'].split()))) for r in [b,c]]
            check((x!=y).sum()==1 and (x<0).sum()==(y<0).sum()+1,'Extra trusted production')
    check(differences==[873620015,873620024,873620052],'Unexpected production changes')
    print('MATCH acquisition, task-specific selection, CPU records, paired intervals, and printed results')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records',type=Path,default=HERE/'records')
    parser.add_argument('--direct-check',action='store_true')
    a=parser.parse_args()
    verify(a.records,a.direct_check)
