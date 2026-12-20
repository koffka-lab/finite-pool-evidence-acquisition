"""Retain frozen MultiPPI and separately validate continuous allocation."""
from verification import verify,freeze,encode,acquire_oracle,START,DRAWS,PILOT,N,C,FRACTIONS
from pools import pools,digest
from estimation import validated_multi
import gzip,json,time,numpy as np
from pathlib import Path
import argparse
def rerun(data,seed,key,cap):
    X,D=data[key]
    rng=np.random.default_rng(seed)
    pilot=rng.choice(N,PILOT,replace=False)
    rs=int(rng.integers(2**31))
    B=int(N*C[0]*cap)
    buy,seen,trace=acquire_oracle(D,B)
    ts=time.process_time()
    mu,info=validated_multi.multippi(X,buy,C,B,pilot,rs)
    row=dict(task=key[0],view=key[1],bank=key[2],cap=cap,seed=seed,method='multippi_dual',
          draw_seed=rs,truth=float(D[:,0].mean()),budget=B,calls=trace,details=info,
          cpu=time.process_time()-ts,paid_hash=digest(D[seen].tobytes()),
          estimate=float(mu),error=float(mu-D[:,0].mean()),loss=100*abs(float(mu-D[:,0].mean())),
          kind='estimation',spent=int(seen.sum(0)@C),counts=seen.sum(0).tolist())
    return dict(run=row,audit=verify(row,data))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    out=p.parse_args().output
    out.mkdir(parents=True,exist_ok=False)
    (out/'design.json').write_bytes(encode(dict(protocol=freeze(),solver=digest(Path(validated_multi.__file__).read_bytes()),
          reason='Retain all original results. Secondary numerical check after observing SLSQP warning statuses. Rerun full matched grid, use independent dual bound before integer rounding.')))
    data,_=pools()
    gaps=[]
    for i in range(DRAWS):
        with gzip.GzipFile(str(out/f'draw_{i:02}.jsonl.gz'),'xb',mtime=0) as f:
            for key in data:
                for cap in FRACTIONS:
                    rec=rerun(data,START+i,key,cap)
                    f.write(encode(rec)+b'\n')
                    gaps.append(rec['run']['details']['gap'])
    print('N, max gap',len(gaps),max(gaps))
