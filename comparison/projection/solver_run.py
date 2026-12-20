"""Recheck MultiPPI using an independently solved continuous design."""
from run import (HERE,SEEDS,CAPS,freeze,sha,enc,core,defaults,np,query,validate,
                 time,lzma,threadpool_limits,datetime,timezone,platform,Path,argparse,json,sys)
import types
sys.path.insert(0,str(HERE.parent/'estimation'))
import validated_multi as alternate

def design():
    return dict(primary_sha256=sha(HERE/'protocol.json'),source_sha256=sha(HERE/'solver_run.py'),
                solver_sha256=sha(Path(alternate.__file__)),seeds=SEEDS,caps=CAPS,
                protocol="Repeat every MultiPPI call on the same seeds and data after identifying nonzero optimizer exit codes. Change only the allocator. Preserve the primary analysis and report sensitivity separately.",
                status="Diagnostic prompted by primary optimizer statuses before examining relative projection performance.")

def world(seed):
    X,p,menu,y,h,meta=core.make_world(seed,defaults())
    alt=types.FunctionType(query.__code__,{**query.__globals__,"FUNCTIONS":{"validated":alternate.multippi}})
    rows=[]
    for b in CAPS:
        store=core.PaidEvidenceStore(menu,X,y,h[0],seed=seed)
        a=alt(X,p,menu,store,seed,"validated",b)
        validate(store,a)
        rows.append(a)
    return dict(seed=seed,feature_hash=meta["feature_hash"],menu_sha256=menu.sha256,arms=rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','run'])
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    lock=HERE/'solver_protocol.json'
    if a.action=='freeze':
        with lock.open('x') as f:json.dump(design(),f,sort_keys=True,indent=2)
        print(sha(lock))
        return
    if not a.output or design()!=json.loads(lock.read_bytes()) or freeze()!=json.loads((HERE/'protocol.json').read_bytes()):
        raise ValueError("Check source or design")
    threadpool_limits(limits=1)
    a.output.mkdir(exist_ok=False,parents=True)
    t=time.perf_counter()
    start=datetime.now(timezone.utc).isoformat()
    hashes={}
    for i in range(0,len(SEEDS),8):
        dst=a.output/f'solver_{i+1:02d}_{i+8:02d}.jsonl.xz'
        with lzma.open(dst,'wb',preset=1) as f:
            for seed in SEEDS[i:i+8]:
                f.write(enc(world(seed)))
                print(seed,round(time.perf_counter()-t,1),flush=True)
        hashes[dst.name]=sha(dst)
    (a.output/'manifest.json').write_bytes(enc(dict(start_utc=start,elapsed=time.perf_counter()-t,
        end_utc=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),
        protocol_sha256=sha(lock),files=hashes)))

if __name__=='__main__':main()
