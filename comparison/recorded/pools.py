"""Checksummed OpenRCA2 evaluation archive to finite incident audit pools.

Only this evaluator reads the benchmark scoring contrasts. No candidate sees
these, or the archived truth, except through paid incident verification.
"""
from pathlib import Path
import hashlib, io, json, zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'inputs' / 'Original_OpenRCA2_Table_Inputs.zip'
S = 'original_openrca2/results/'
SYSTEMS = ('hs','otel-demo','ts')
VIEWS = ('broad32','service32')
TASKS = ('coarse','fine')
SEEDS = (20261801,20261802,20261803)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def unpack(z, key):
    base = S + key + '/'
    hashes = json.loads(z.read(base+'COMMITTED.json'))['files']
    arrays = z.read(base+'arrays.npz')
    if digest(arrays) != hashes['arrays.npz'] or digest(z.read(base+'record.json')) != hashes['record.json']:
        raise ValueError('Unverified archive member '+base)
    with np.load(io.BytesIO(arrays),allow_pickle=False) as a:
        return {k:a[k] for k in a if k.endswith('_Q') or k.startswith('test_') or k.endswith('_paired_ce')}


def pools():
    expected = json.loads((ROOT/'PACKAGE_INPUT_HASHES.json').read_text())[str(ARCHIVE.relative_to(ROOT))]
    if digest(ARCHIVE.read_bytes()) != expected:
        raise ValueError('Archive mismatch')
    scores, truths, mats, identity, detail = {}, {}, {}, {}, []
    with zipfile.ZipFile(ARCHIVE) as z:
        saved = unpack(z,'score')
        reported = json.loads(z.read(S+'score/record.json'))['panels']
        for m in SYSTEMS:
            for t in TASKS:
                # D = CE(ref) - CE(comparator). Across all stored policies each
                # incident must have exactly ONE matching class. No tie imputation.
                match = None
                for v in VIEWS:
                    for seed in SEEDS:
                        key = f'{m}__{v}__{t}__{seed}'
                        a = unpack(z,'final/'+key)
                        mats[m,t,v,seed] = a
                        ids = tuple(zip(a['test_indices'].tolist(),a['test_groups'].tolist(),a['test_client'].tolist()))
                        if ids != identity.setdefault(m,ids) or len(set(ids)) != len(ids):
                            raise ValueError('Unaligned incident order')
                        if not np.isclose(a['test_weights'].sum(),1):
                            raise ValueError('Client weights')
                        for sel in ('guarded','mcdm'):
                            d = np.log(a[sel+'_Q'])-np.log(a['reference_Q'])
                            ok = np.abs(d-saved[key+'_'+sel+'_paired_ce'][:,None]) < 1e-10
                            match = ok if match is None else (match & ok)
                if not (match.sum(1)==1).all():
                    raise ValueError('Ambiguous or missing evaluation reference')
                truths[m,t]=match.argmax(1)
                detail.append(dict(system=m,task=t,rows=len(match),unique=int((match.sum(1)==1).sum()),
                                   namespaces=len(set(k[1] for k in identity[m]))))
        for row in reported:
            m,t,v,sel=[row[k] for k in ('system','task','view','selector')]
            y=truths[m,t]
            for pred,side in [('reference','reference'),(sel,'candidate')]:
                acc=[]; ce=[]
                for seed in SEEDS:
                    a=mats[m,t,v,seed]
                    q=a[pred+'_Q']
                    w=a['test_weights']
                    acc.append(float(w@(q.argmax(1)==y)))
                    ce.append(float(-w@np.log(q[np.arange(len(y)),y])))
                for measure,arr in (('ce',ce),('accuracy',acc)):
                    k='mean_'+side+'_'+measure
                    scores.setdefault(k,[]).append(float(abs(np.mean(arr)-row[k])))
        if len(reported)!=24 or max(map(max,scores.values()))>1e-10:
            raise AssertionError(scores)
    out={}
    for t in TASKS:
        for v,other in zip(VIEWS,VIEWS[::-1]):
            for seed in SEEDS:
                X=[]; data=[]
                for i,m in enumerate(SYSTEMS):
                    a,b=mats[m,t,v,seed],mats[m,t,other,seed]
                    q=a['reference_Q']
                    j=q.argmax(1)
                    rank=np.sort(q,axis=1)
                    # The evaluated predictor and metadata are known to everyone.
                    X.append(np.column_stack([np.eye(3)[np.full(len(j),i)],np.eye(3)[a['test_client']],
                        rank[:,-1],rank[:,-1]-rank[:,-2],-(q*np.log(q)).sum(1)/np.log(q.shape[1])]))
                    # Target is reference top-1 error, proxy = 1 - mass assigned
                    # by the queried model to that reference decision.
                    proxies=[1-P[np.arange(len(j)),j] for P in (b['reference_Q'],a['guarded_Q'],b['guarded_Q'])]
                    data.append(np.column_stack([j!=truths[m,t],*proxies]))
                mat=np.vstack(data)
                if mat.shape!=(146,4) or not np.isfinite(mat).all() or not ((mat>=0)&(mat<=1)).all():
                    raise ValueError('Invalid evaluation pool')
                out[t,v,seed]=(np.vstack(X),mat)
    receipt=dict(archive_sha256=expected,panels=detail,checked_metrics=sum(map(len,scores.values())),
                 max_discrepancy={k:max(v) for k,v in scores.items()},
                 target='Unweighted fraction of 146 incidents with an incorrect reference top-1 decision.',
                 incidence_order=['hs','otel-demo','ts'],input_sha256={str(k):digest(x.tobytes()+d.tobytes()) for k,(x,d) in out.items()})
    return out,receipt

if __name__=='__main__':
    print(json.dumps(pools()[1],indent=2))
