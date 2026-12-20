"""Export one aggregate per policy and acquisition run without case identifiers."""
from pathlib import Path
import csv, json, gzip, argparse
HERE = Path(__file__).resolve().parent

def export(out):
    pairs = [('tkde/records', None), ('tkdd/results', ['fusion','public','proxy'])]
    n = 0
    with out.open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['task','view','bank','seed','cap','budget','spent','method','mistakes','total'])
        for name, modes in pairs:
            for file in sorted((HERE/name).glob('draw*.jsonl.gz')):
                with gzip.open(file) as inp:
                    for r in map(json.loads, inp):
                        if modes:
                            choices = zip(modes, r['errors'], strict=True)
                            panel = [r[k] for k in ('task','view','bank')]
                        else:
                            choices = [(r['arm'], r['errors'])]
                            panel = r['panel']
                        for method, count in choices:
                            w.writerow([*panel,r['seed'],r['cap'],r['budget'],r['spent'],method,count,146])
                            n += 1
    if n != 3456:
        raise ValueError(f'Expected 3456 aggregate rows, obtained {n}')
if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    export(p.parse_args().output)
