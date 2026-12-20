"""Reconstruct new point estimates from public features and purchased codes only."""
import argparse
import json
from acquire import HERE, core, protocol, np, Path
from pack import unpack


def projected(x, menu, arm, branch):
    # Use the scalar inverse for uniform replacement rather than the
    # full pseudoinverse from the matrix executor.
    base = arm['adaptive']
    record = base[branch]
    if not record['production']:
        if record['estimate'] is not None:
            raise ValueError('Missing production on a returned estimate')
        return None
    values = []
    for i,s,ids,codes,_,_ in record['production']:
        known = {j:v for c,k,js,y,*_ in base['audits'] if c==i and k==-1
                 for j,v in zip(js,y,strict=True)}
        if set(known).intersection(ids):
            raise ValueError('Audited case used in production')
        exact = sum(x[i][j,0]*(v<3) for j,v in known.items())
        if s==-1:
            corrected = np.asarray(codes)<3
        else:
            h = base['plans'][i]['nominal']
            group = h // len(menu.manifest['permutations'])
            r = menu.manifest['noise_profiles'][group][s]
            digit = np.asarray(codes)<(1 if s==0 else 3)
            corrected = (digit-r/4)/(1-r)
        values.append((exact+(1024-len(known))*np.mean(x[i][ids,0]*corrected))/1024)
    return abs(float(np.mean(values))-record['estimate'])


def fixed(x, menu, arm):
    record = arm['dictionary']
    values = []
    for i in range(8):
        gold, family, *deploy = [r for r in record['receipts'] if r[0]==i]
        if gold[2] != family[2] or len(gold[2])!=32 or gold[1]!=-1 or family[1]!=0:
            raise ValueError('Unpaired pilot')
        pilot = np.asarray(gold[2])
        labels = np.asarray(gold[3])
        matches = int((labels//3 == np.asarray(family[3])).sum())
        choices = menu.manifest['family_uniform_replacement_probabilities']
        r = max(choices,key=lambda v:(1-3*v/4)**matches * (v/4)**(32-matches))
        if r!=record['rates'][i]:
            raise ValueError('Incorrect profile')
        g = np.sum(x[i][pilot,0]*(labels<3))
        ids = np.concatenate([r[2] for r in deploy])
        if np.intersect1d(pilot,ids).size:
            raise ValueError('A pilot case reappeared in deployment')
        first = np.concatenate([r[3] for r in deploy])==0
        f = x[i][ids,0]
        corrected = (np.mean(f*first)-r*np.mean(f)/4)/(1-r)
        values.append((g+992*corrected)/1024)
    return abs(float(np.mean(values))-record['estimate'])


def check(path):
    cfg = protocol()
    errors = []
    for w in unpack(path):
        X,_,menu,_,_,meta = core.make_world(w['seed'],cfg)
        if meta['feature_hash']!=w['feature_hash'] or menu.sha256!=w['menu_sha256']:
            raise ValueError('Public data mismatch')
        for arm in w['arms']:
            errors.append(fixed(X,menu,arm))
            for branch in ('pooled','capped'):
                diff = projected(X,menu,arm,branch)
                if diff is not None:
                    errors.append(diff)
    if not np.isfinite(errors).all() or max(errors)>1e-12:
        raise ValueError('Reconstruction error')
    print(json.dumps(dict(reconstructed=len(errors),max_absolute_error=max(errors)),sort_keys=True))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--records',type=Path,default=HERE/'receipts.jsonl.xz')
    check(parser.parse_args().records)
