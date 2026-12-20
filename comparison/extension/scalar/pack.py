"""Lossless compact receipts. Only public random permutations and repeat counters are implicit."""
import argparse
import hashlib
import json
import lzma

from acquire import Path, PILOT, encoded, np, protocol


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def transform(world, restore):
    seed = world['seed']
    def ids(row, expected, counter):
        ident = expected.tolist()
        uses = counter[expected].tolist() if row[1] >= 0 else ident
        counter[expected] += 1
        if restore:
            row[2], row[4] = ident, uses
        else:
            if row[2] != ident or row[4] != uses:
                raise ValueError('Unexpected measurement identity')
            row[2], row[4] = None, None
    for arm in world['arms']:
        a = arm['adaptive']
        for i in range(8):
            pilot = np.random.default_rng([seed,i,762511]).permutation(1024)[:PILOT]
            remain = np.setdiff1d(np.arange(1024),pilot)
            rng = np.random.default_rng([seed,i,731221199])
            counter = np.zeros(1024,dtype=int)
            sequence = [r for r in arm['dictionary']['receipts'] if r[0] == i]
            ids(sequence[0],pilot,counter.copy())
            ids(sequence[1],pilot,counter)
            for row in sequence[2:]:
                ids(row,rng.permutation(remain)[:len(row[3])],counter)
            known = {j for c,s,js,*_ in a['audits'] if c == i and s == -1 for j in js}
            remain = np.setdiff1d(np.arange(1024),sorted(known))
            for branch in ('capped','pooled'):
                if not a[branch]['production']:
                    continue
                row = a[branch]['production'][i]
                rng = np.random.default_rng([seed+1000,0,i,row[1]+1,640229])
                ids(row,rng.choice(remain,len(row[3]),replace=False),np.zeros(1024,dtype=int))
    return world


def unpack(path):
    with lzma.open(path,'rb') as f:
        for seed,line in zip(protocol()['confirmation_seeds'], f, strict=True):
            sha, w = json.loads(line)
            if seed != w['seed'] or digest(encoded(transform(w,True))) != sha:
                raise ValueError('Reconstruction mismatch')
            yield w


def pack(folder, path):
    with lzma.open(path,'xb',preset=2) as f:
        for seed in protocol()['confirmation_seeds']:
            with lzma.open(folder/f'{seed}.json.xz','rb') as r:
                raw = r.read()
            w = transform(json.loads(raw),False)
            line = encoded([digest(raw),w])
            if encoded(transform(w,True)) != raw:
                raise ValueError('Lossy archive')
            f.write(line+b'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    pack(args.folder,args.output)
    print('Verified', sum(1 for _ in unpack(args.output)), 'worlds')
