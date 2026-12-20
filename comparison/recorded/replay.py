"""Replay a complete matched set on the first archived panel at each budget."""
import gzip, json
from study import HERE,pools,job,START,encode,FRACTIONS
from verification import extra
from dual import rerun

data,_=pools()
key=next(iter(data))
actual=[]
for b in FRACTIONS:
    actual.extend(json.loads(x) for x in job((key,b,START,*data[key])).splitlines())
actual.extend(extra({key:data[key]},START))
actual.extend(rerun(data,START,key,b)['run'] for b in FRACTIONS)
old=[]
for folder in ('records','validation','dual_results'):
    with gzip.open(HERE/folder/'draw_00.jsonl.gz') as f:
        for item in map(json.loads,f):
            if folder=='validation' and not item.get('pilot_sensitivity'): continue
            r=item.get('run',item.get('pilot_sensitivity',item))
            if (r['task'],r['view'],r['bank'])==key:old.append(r)
def norm(rows):
    return { (r['cap'],r['method']):encode({k:v for k,v in r.items() if k!='cpu'}) for r in rows}
if len(actual)!=33 or len(old)!=33:raise ValueError('Missing arm')
a,b=norm(actual),norm(old)
if a!=b:raise ValueError([k for k in a if a[k]!=b.get(k)])
print('Reproduced all 33 selected runs including ledgers, policies and outcomes. CPU clocks excluded.')
