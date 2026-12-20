"""Optional additional producer of missing blocks when both ends are running."""
import argparse
import csv
import gzip
import io
import json
import os
from pathlib import Path
import time

from package import read
from run import SEEDS, pools, study, evaluate


def stream(path):
    return read(path/"requests.csv.gz",open_stream=True)


def bridge(forward, reverse, out):
    start = time.monotonic()
    out.mkdir(exist_ok=False,parents=True)
    data, receipt = pools()
    study.init()
    design = (forward/"design.json").read_bytes()
    if ((reverse/"design.json").read_bytes()!=design or
            receipt["archive_sha256"] != json.loads(design)["input"]):
        raise ValueError("Different input or designs")
    run_ids, produced, cpu = [], {}, 0.
    while True:
        header, prefix = stream(forward)
        other, suffix = stream(reverse)
        if header!=other:
            raise ValueError("Ledger header")
        for part in (prefix,suffix):
            if any(produced[s]!=part[s] for s in produced.keys() & part.keys()):
                raise ValueError("Overlapping producer disagreement")
        missing = sorted(set(SEEDS)-prefix.keys()-suffix.keys()-produced.keys())
        if not missing:
            break
        # Fill from the interior out, allowing both ends to make progress.
        seed = missing[round(.6*(len(missing)-1))]
        t = time.process_time()
        buff = io.StringIO(newline="")
        writer = csv.DictWriter(buff, fieldnames=header.decode().strip().split(","),lineterminator="\n")
        for key,(x,d) in data.items():
            writer.writerows(evaluate(seed,key,x,d))
        cpu += time.process_time()-t
        produced[seed] = buff.getvalue().encode()
        run_ids.append(seed)
        with gzip.GzipFile(str(out/f"{seed}.csv.gz"),"xb",mtime=0) as f:
            f.write(header+produced[seed])
        print(seed,len(run_ids),"additional,",len(missing)-1,"outstanding before other workers,",
              round(time.monotonic()-start,2),"elapsed,",round(cpu,2),"CPU",flush=True)
    # Preserve the live forward file under its own name. Publish the completed
    # contiguous prefix for the reverse producer and the concurrent verifier.
    if produced:
        split = min(suffix)
        if not set(range(SEEDS[0],split)) <= (produced.keys() | prefix.keys()):
            raise ValueError("Incomplete union")
        original = forward/"requests.csv.gz"
        merged = out/"merged.csv.gz"
        prefix.update(produced)
        with gzip.GzipFile(str(merged),"xb",mtime=0) as f:
            f.write(header)
            for seed in range(SEEDS[0],split):
                f.write(prefix[seed])
        os.link(original,out/"forward_in_progress.csv.gz")
        os.replace(merged,original)
    info = dict(worker_task_cpu=cpu,elapsed=time.monotonic()-start,draws=run_ids)
    (out/"timing.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("forward","reverse","out"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    bridge(args.forward,args.reverse,args.out)
