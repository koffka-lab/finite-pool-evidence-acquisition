"""Reproduce the new saved-result analysis and finite mathematical checks."""
from pathlib import Path
import argparse,subprocess,sys,shutil,json,hashlib
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Choose a new empty output directory.')
    if out==ROOT or ROOT in out.parents and out.parts[len(ROOT.parts)] not in ('verification','replay'):
        raise ValueError('Use a separate directory, or an output under verification/ or replay/.')
    out.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,str(ROOT/'novelty/calibration_stopping/reproduce_saved.py'),'--output',str(out/'calibration_stopping')],check=True)
    theory=out/'theory';theory.mkdir()
    for name in ('verify_constructive_policy.py','frozen_verification_protocol.json'):
        shutil.copy2(ROOT/'novelty/theory'/name,theory/name)
    subprocess.run([sys.executable,str(theory/'verify_constructive_policy.py')],check=True)
    receipt={'new_data_acquired':False,'models_fitted':False,'scope':'Reanalyze the 64 saved confirmation worlds and rerun 78 finite mathematical checks in a new output directory. Prior immutable studies use reproduce_tables.py.','outputs':{str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}}
    (out/'REPLAY_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'output':str(out),'new_data_acquired':False,'files':len(receipt['outputs'])}))
if __name__=='__main__':main()
