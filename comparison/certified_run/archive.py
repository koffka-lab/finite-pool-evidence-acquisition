"""Losslessly pack the scientific and resource records into 8-world xz streams."""
from pathlib import Path
import argparse, gzip, json, lzma, shutil, time
from experiment import HERE, sha, encoded

def pack(source,out,follow=False):
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    cfg=json.loads((HERE/'protocol.json').read_bytes())
    seeds=cfg['confirmation_seeds']
    def wait(p):
        while not p.exists():
            if not follow: raise FileNotFoundError(p)
            time.sleep(2)
    hashes={}
    members={}
    for k in range(0,len(seeds),8):
        target=out/f'worlds_{k+1:02d}_{k+8:02d}.jsonl.xz'
        with lzma.open(target,'wb',preset=2) as sink:
            for seed in seeds[k:k+8]:
                src=source/f'{seed}.jsonl.gz'
                wait(src)
                data=gzip.decompress(src.read_bytes())
                if len(data.splitlines())!=20: raise ValueError(seed)
                members[str(seed)]=sha(data)
                sink.write(data)
        hashes[target.name]=sha(target.read_bytes())
        print(target.name,target.stat().st_size,flush=True)
    wait(source/'execution.json')
    shutil.copyfile(source/'execution.json',out/'execution.json')
    hashes['execution.json']=sha((out/'execution.json').read_bytes())
    (out/'manifest.json').write_text(json.dumps(dict(files=hashes,worlds=members),indent=2,sort_keys=True)+'\n')

def unpack(folder):
    manifest=json.loads((folder/'manifest.json').read_bytes())
    for name,h in manifest['files'].items():
        if sha((folder/name).read_bytes())!=h: raise ValueError(name)
    for path in sorted(folder.glob('worlds_*.jsonl.xz')):
        with lzma.open(path,'rb') as fp:
            for _ in range(8):
                raw=[fp.readline() for j in range(20)]
                meta,*records,times=map(json.loads,raw)
                if sha(b''.join(raw))!=manifest['worlds'][str(meta['seed'])]:
                    raise ValueError('World integrity check failed')
                yield meta,records,times
            if fp.read(): raise ValueError('Unexpected trailing bytes')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--follow', action='store_true')
    a=p.parse_args()
    pack(a.source,a.output,a.follow)
