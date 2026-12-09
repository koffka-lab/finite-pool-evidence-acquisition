"""Build the main article and technical supplement with resolved external labels."""
from pathlib import Path
import subprocess,shutil,json,time
ROOT=Path(__file__).resolve().parents[1];M=ROOT/'manuscript';logs=ROOT/'novelty/build_logs';logs.mkdir(exist_ok=True)
def main():
    engine='tectonic' if shutil.which('tectonic') else 'latexmk'
    runs=[]
    for i,name in enumerate(('manuscript','supplement','manuscript','supplement'),1):
        command=([engine,'--keep-logs','--keep-intermediates',name+'.tex'] if engine=='tectonic' else [engine,'-pdf','-interaction=nonstopmode','-halt-on-error',name+'.tex'])
        start=time.perf_counter();log=logs/f'{i}_{name}.log'
        with log.open('w') as stream:r=subprocess.run(command,cwd=M,stdout=stream,stderr=subprocess.STDOUT)
        record={'document':name,'returncode':r.returncode,'elapsed_seconds':time.perf_counter()-start,'log':str(log.relative_to(ROOT))};runs.append(record)
        print(json.dumps(record),flush=True)
        if r.returncode:raise SystemExit('Build failed; inspect '+str(log))
    (logs/'build_receipt.json').write_text(json.dumps({'engine':engine,'runs':runs},indent=2)+'\n')
if __name__=='__main__':main()
