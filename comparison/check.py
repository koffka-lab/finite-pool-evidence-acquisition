"""Verify the checkout and independently reconstruct reported outcomes. Standard library only."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import json, csv, hashlib, math, gzip, lzma, subprocess, sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads((BASE/path).read_bytes())

def rows(path):
    with (BASE/path).open(newline='', encoding='utf8') as fp:
        yield from csv.DictReader(fp)

def near(a,b,tol=1e-7):
    check(math.isclose(float(a),float(b),abs_tol=tol,rel_tol=1e-9),f'{a} differs from {b}')

def groups(rs,*fields):
    by = defaultdict(list)
    for r in rs:
        by[tuple(r[k] for k in fields)].append(r)
    return by

def ledgers(entries):
    expected = {name for name in entries if not name.startswith('extension/') and name.endswith(('.jsonl.gz', '.jsonl.xz'))}
    seen = set()
    for row in rows('LEDGERS.csv'):
        name = row['original_path']
        check(name in expected and name not in seen, 'Unexpected or duplicate ledger: '+name)
        check(row['in_checkout'] == '1' and row['original_sha256'] == entries[name],
              'Ledger inventory mismatch: '+name)
        unpack = gzip.open if name.endswith('.gz') else lzma.open
        with unpack(BASE/name, 'rb') as stream:
            check(bool(stream.read(1)), 'Empty ledger: '+name)
            while stream.read(1024*1024):
                pass  # Reading to EOF verifies the compressed stream and its checksum.
        seen.add(name)
    check(seen == expected and len(seen) == 110, 'Incomplete ledger inventory')
    print('Verified 110 original event files and compressed streams')

def hashes():
    manifest=BASE/'MANIFEST.sha256'
    entries={}
    for line in manifest.read_text().splitlines():
        h, name=line.split('  ',1)
        check(name not in entries and (BASE/name).resolve().is_relative_to(BASE),'Invalid manifest entry')
        entries[name]=h
        check(digest(BASE/name)==h,'File changed: '+name)
    ledgers(entries)
    for name in entries:
        if name.startswith('extension/') and name.endswith(('.gz', '.xz')):
            with (gzip.open if name.endswith('.gz') else lzma.open)(BASE/name,'rb') as f:
                check(f.read(1),name)
                while f.read(1 << 20): pass
    for path in (BASE/'extension').rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            check(str(path.relative_to(BASE)) in entries,'Unlisted extension file: '+str(path))
    for prefix,key,loc in [('projection','source_hashes',ROOT),('certified_run','source_sha256',ROOT),('recorded','sources',BASE)]:
        lock=read(prefix+'/protocol.json')
        for path,h in lock[key].items():
            check(digest(loc/path)==h, 'Source changed: '+path)
    for lock,key,path in [
        ('recorded/secondary_protocol.json','script_sha256','recorded/verification.py'),
        ('recorded/secondary_protocol.json','original_sha256','recorded/protocol.json'),
        ('projection/solver_protocol.json','source_sha256','projection/solver_run.py'),
        ('projection/solver_protocol.json','solver_sha256','estimation/validated_multi.py'),
        ('projection/pilot_protocol.json','source_sha256','projection/ppat_pilot.py'),
        ('refinement/results/summary.json','checks_sha256','refinement/results/checks.csv'),
        ('refinement/results/summary.json','verification_code_sha256','refinement/verify.py'),
        ('certified_run/results/audit.json','protocol_sha256','certified_run/protocol.json')]:
        check(read(lock)[key]==digest(BASE/path),path)
    old=read('../PACKAGE_INPUT_HASHES.json')
    key='inputs/Original_OpenRCA2_Table_Inputs.zip'
    inputs=read('recorded/records/input_check.json')
    check(digest(ROOT/key)==inputs['archive_sha256']==old[key],'OpenRCA2 archive')
    check(inputs['checked_metrics']==96 and max(inputs['max_discrepancy'].values())==0,'Metric replay')
    for k,v in read('paper/build_report.json').items():
        check(v['sha256']==digest(BASE/'paper'/(k+'.pdf')) and not v['issues'],k)
    check(digest(BASE/'paper/ESM_1.pdf') == digest(BASE/'paper/supplement.pdf'), 'Online Resource 1')
    print('Verified',len(entries),'files, study source locks, original incident archive and both PDFs')

def main():
    hashes()
    ref=read('refinement/results/summary.json')
    check(ref['ordered_kl_checks']==16870 and ref['max_abs_gap']<2.3e-15 and
          ref['total']==len(list(rows('refinement/results/checks.csv')))==158,'Theory checks')
    prefix='certified_run/results/'
    c=groups(rows(prefix+'requests.csv'),'task','radius','policy')
    check(len(c)==18,'Stopping cells')
    seeds={str(i) for i in range(731220001,731220065)}
    for cell in rows(prefix+'cells.csv'):
        key=cell['task'],cell['radius'],cell['policy']
        g=c[key]
        check(len(g)==64 and {r['seed'] for r in g}==seeds,'Worlds')
        near(mean(float(x['tariff_pct']) for x in g),cell['mean_tariff_pct'])
        near(sum(int(x['success']) for x in g),cell['returns'])
        for r in g:
            near(100*float(r['tariff'])/float(r['census']),r['tariff_pct'])
            check(float(r['tariff_pct'])<=25+1e-9,'Hard cap')
            if int(r['success']):
                check(float(r['error'])<=float(r['certified_bound'])+1e-9<=float(r['radius'])+2e-9,'Error bound')
    check(sum(int(r['success']) for g in c.values() for r in g)==863,'Return count')
    for t,expected in [('coarse',(0.97,58.59)),('fine',(1.53,45.65))]:
        x=[c[t,'0.1',p] for p in ('adaptive','fixed','first')]
        check(all(int(r['success']) for g in x for r in g),'Primary return count')
        a,b,d=[mean(float(r['tariff_pct']) for r in g) for g in x]
        for rate,v in zip([b,d],expected):
            near(round(100*(1-a/rate),2),v)
    print('Verified 1,152 matrix requests, 863 certified returns and primary cost reductions')
    p=groups(rows('projection/analysis/worlds.csv'),'method','cap')
    check(len(p)==9 and all(len(g)==64 for g in p.values()),'Coordinate comparisons')
    for s in rows('projection/analysis/summary.csv'):
        g=p[s['method'],s['cap']]
        check({r['seed'] for r in g}==seeds,'Unmatched projection')
        err=[abs(float(r['estimate'])-float(r['truth'])) for r in g]
        near(mean(err),s['mae'])
        near(math.sqrt(mean(e*e for e in err)),s['rmse'])
        check(all(float(x['cost_percent'])<=100*float(x['cap'])+1e-8 for x in g),'Projection cap')
    check(sum(int(s['continuous_gap_passes']) for s in rows('projection/solver_analysis/solver_summary.csv'))==1024,'Dual validation')
    print('Verified scalar estimates and 1,024 independent continuous allocation checks')
    rdir='recorded/results/'
    r=groups(rows(rdir+'requests.csv'),'method','cap')
    check(len(r)==33 and all(len(g)==192 for g in r.values()),'Unbalanced incident conditions')
    key=lambda x: tuple(x[k] for k in ('task','view','bank','seed'))
    keys={key(x) for x in next(iter(r.values()))}
    check(len(keys)==192 and all({key(x) for x in g}==keys for g in r.values()),'Unpaired panels')
    for s in rows(rdir+'primary.csv'):
        g=r[s['method'],s['cap']]
        near(mean(float(x['loss']) for x in g),s['mean_loss'])
        near(mean(float(x['spent']) for x in g),s['spent'])
        for x in g:
            check(float(x['spent'])<=float(x['budget']) and float(x['cost_from_training'])==4600+float(x['spent']),'Price')
    h=groups(rows(rdir+'verification.csv'),'method','cap','epsilon')
    total=misses=0
    check(len(h)==99,'Verification cells')
    costs={(x['method'],x['cap'],key(x)):int(x['spent']) for g in r.values() for x in g}
    for s in rows(rdir+'certificate.csv'):
        g=h[s['method'],s['cap'],s['epsilon']]
        check(len(g)==192 and {key(x) for x in g}==keys,'Audit draws')
        for x in g:
            check(costs[x['method'],x['cap'],key(x)]+40*int(x['followup'])==int(x['tariff'])<=4380,'Audit tariff')
            err=abs(float(x['truth'])-float(x['estimate']))
            check(not int(x['success']) or float(x['radius'])<=float(x['epsilon'])+1e-9,'Verification radius')
            if abs(err-float(x['epsilon']))>1e-9:
                check(int(x['misses'])==int(x['success'])*(err>float(x['epsilon'])),'Audit miss')
        near(sum(int(x['success']) for x in g),s['returns'])
        near(sum(int(x['misses']) for x in g),s['misses'])
        total+=int(s['returns'])
        misses+=int(s['misses'])
    check((total,misses)==(7571,13),'Verification totals')
    print('Verified 6,336 initial requests and 19,008 dependent audit checks, including 13 erroneous returns')
    v=groups(rows('venues/outcomes.csv'),'method','cap')
    check(len(v)==18 and all(len(g)==192 and {key(x) for x in g}==keys for g in v.values()),'Venue comparisons')
    for g in v.values():
        check(all(int(x['spent'])<=int(x['budget']) and int(x['total'])==146 for x in g),'Correction budgets')
    def rate(m,cap):
        return mean(100*int(x['mistakes'])/146 for x in v[m,cap])
    for s in rows('venues/tkde/records/summary.csv'):
        near(rate('chase',s['cap']),s['chase_error_pct'])
        near(rate(s['comparison'],s['cap']),s['comparison_error_pct'])
    for s in rows('venues/tkdd/results/summary.csv'):
        m,cap=s['method'],s['cap']
        near(rate(m,cap) if (m,cap) in v else mean(float(x['loss']) for x in r[m,cap]),s['error_pct'])
    cross=groups(rows('venues/icdm/results/requests.csv'),'cap')
    for s in rows('venues/icdm/results/summary.csv'):
        g=cross[s['cap'],]
        check(len(g)==192 and {key(x) for x in g}==keys,'Cross-fit panels')
        near(mean(float(x['mae']) for x in g),s['mae_pp'])
    print('Verified additional Cross-PPI, prediction-change and dual-view comparisons')
if __name__=='__main__':
    main()
    subprocess.run([sys.executable, '-B', BASE/'refinement/verify_gaps.py'], check=True)
    subprocess.run([sys.executable,'-B',BASE/'extension/verify.py'], check=True)

    scorecard = subprocess.check_output([sys.executable, '-B', BASE/'extension/results.py'])
    check(scorecard == (BASE/'extension/RESULTS.md').read_bytes(), 'Extension scorecard')
    print('Verified the results summary and 60 incident means in the manuscript')
