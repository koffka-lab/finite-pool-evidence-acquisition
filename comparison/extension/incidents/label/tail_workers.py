"""Optionally complete the last seeds in reverse order while run.py works forward."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import io
import json
from pathlib import Path
import time

from package import read
from run import SEEDS, FRACTIONS, ARMS, job, pools, study


def tail(source, out, workers):
    start = time.monotonic()
    out.mkdir(exist_ok=False,parents=True)
    data, receipt = pools()
    design = (source/"design.json").read_bytes()
    if receipt["archive_sha256"] != json.loads(design)["input"]:
        raise ValueError("Changed input")
    (out/"design.json").write_bytes(design)
    cpu = 0.
    with ProcessPoolExecutor(workers,initializer=study.init) as pool, \
            gzip.GzipFile(str(out/"requests.csv.gz"),"xb",compresslevel=6,mtime=0) as gz, \
            io.TextIOWrapper(gz,newline="") as f:
        for i, seed in enumerate(reversed(SEEDS)):
            jobs = [(seed,k,x,d) for k,(x,d) in data.items()]
            for j,(rows,t) in enumerate(pool.map(job,jobs)):
                if not i and not j:
                    writer = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                cpu += t
            f.flush()
            _, existing = read(source/"requests.csv.gz",open_stream=True)
            print(f"{i+1} suffix, {len(existing)} prefix, {time.monotonic()-start:.2f}s elapsed, "
                  f"{cpu:.2f}s CPU",flush=True)
            if seed in existing or seed == SEEDS[0]:
                break
    clock = dict(workers=workers, worker_task_cpu=cpu, elapsed=time.monotonic()-start,
                 first=seed, last=SEEDS[-1],requests=(i+1)*len(data)*len(FRACTIONS)*len(ARMS))
    (out/"timing.json").write_text(json.dumps(clock,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    tail(args.source,args.out,args.workers)
