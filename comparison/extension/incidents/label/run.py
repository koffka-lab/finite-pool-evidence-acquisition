"""Repeat the published incident-labeling policies with fresh paired randomizations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
import gzip
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
sys.path.insert(0, str(BASE / "recorded"))
import study
from pools import pools, digest
from study import C, PILOT, FRACTIONS, LABEL, encode, acquire_oracle
from labeling import methods
from venues.tkde import run as tkde
from venues.tkdd import run as tkdd

FIRST, DRAWS, N = 881220001, 64, 146
SEEDS = range(FIRST, FIRST + DRAWS)
ARMS = tuple(m.__name__ for m in LABEL) + tkde.ARMS[:2] + tkdd.ARMS


def memoize(fn):
    """One seed and panel only. Cache pure fits with identical inputs and random state.

    The last argument is a NumPy Generator. Replay its post-fit state on hits.
    Neither receipts nor purchase functions enter the cache.
    """
    cache = {}
    def wrapper(*args):
        rng = args[-1]
        key = (encode(rng.bit_generator.state), *(
            (x.shape, x.strides, x.dtype.str, x.tobytes()) if isinstance(x, np.ndarray) else x
            for x in args[:-1]))
        if key not in cache:
            result = fn(*args)
            cache[key] = result, rng.bit_generator.state
        result, state = cache[key]
        rng.bit_generator.state = state
        return result
    return wrapper


def bits(values):
    return np.packbits(values).tobytes().hex()


def evaluate(seed, key, X, D, cached=True):
    rng = np.random.default_rng(seed)
    pilot = rng.choice(N, PILOT, replace=False)
    rs = int(rng.integers(2**31))
    X.setflags(write=False)
    rows = []
    with ExitStack() as stack:
        if cached:
            for name in ("_represent", "_embedding", "_boost"):
                stack.enter_context(patch.object(methods, name, memoize(getattr(methods, name))))
        for cap in FRACTIONS:
            B = int(cap * N * C[0])
            for arm in ARMS[:-2]:
                buy, seen, trace = acquire_oracle(D, B)
                if arm in tkde.ARMS[:2]:
                    pred, _ = tkde.policy(X, buy, B, pilot.copy(), rs, arm)
                    outputs = [(arm, pred, {})]
                elif arm == tkdd.ARMS[0]:
                    pred, _ = tkdd.dual_view(X, buy, C.copy(), B, pilot.copy(), rs)
                    outputs = [(a, p, {}) for a, p in zip(tkdd.ARMS, pred, strict=True)]
                else:
                    fn = LABEL[ARMS.index(arm)]
                    pred, info = fn(X, buy, C.copy(), B, pilot.copy(), rs)
                    outputs = [(arm, pred, info)]
                gold = seen[:, 0]
                counts = seen.sum(0)
                spent = int(counts @ C)
                if not gold[pilot].all() or spent > B:
                    raise ValueError("Pilot or budget")
                for name, pred, info in outputs:
                    wrong = pred != D[:, 0]
                    if wrong[gold].any() or not np.isin(pred, [0, 1]).all():
                        raise ValueError("Invalid predictions")
                    row = dict(seed=seed, task=key[0], view=key[1], bank=key[2], cap=cap,
                               method=name, draw_seed=rs, budget=B, spent=spent,
                               total_with_bank=spent+4600, gold=counts[0], proxy1=counts[1],
                               proxy2=counts[2], proxy3=counts[3], errors=int(wrong.sum()),
                               predicted_errors=int(pred.sum()), true_errors=int(D[:,0].sum()),
                               accepted="", wrong_accepted="", abstained="", accepted_bits="",
                               gate=info.get("gate_status", ""), pred_bits=bits(pred),
                               calls=encode(trace).decode(), paid_hash=digest(D[seen].tobytes()))
                    if name in ("calm_ts", "salient"):
                        a, b = (np.array(info[k], int) for k in ("accepted_indices", "abstained_indices"))
                        partition = np.sort(np.r_[np.flatnonzero(gold), a, b])
                        if (not np.array_equal(partition, np.arange(N))
                                or spent != info["spent"] or info["source_counts"] != counts.tolist()):
                            raise ValueError("Selective partition or spend")
                        row.update(accepted=len(a), wrong_accepted=int(wrong[a].sum()),
                                   abstained=len(b), accepted_bits=bits(np.isin(np.arange(N), a)))
                    rows.append(row)
    return rows


def job(args):
    t = time.process_time()
    rows = evaluate(*args)
    return rows, time.process_time()-t


def run(out, workers):
    start = time.monotonic()
    out.mkdir(exist_ok=False, parents=True)
    data, receipt = pools()
    if len(data)!=12 or receipt!=json.loads((BASE/"recorded/records/input_check.json").read_text()):
        raise ValueError("Recorded pool changed")
    design = dict(recorded=study.protocol(), first=FIRST, draws=DRAWS, methods=ARMS,
                  input=receipt["archive_sha256"], source={str(p.relative_to(BASE)):digest(p.read_bytes())
                    for p in (HERE/"run.py", Path(tkde.__file__), Path(tkdd.__file__))})
    (out/"design.json").write_text(json.dumps(design, indent=2, sort_keys=True)+"\n")
    jobs = [(seed, k, X, D) for seed in SEEDS for k, (X, D) in data.items()]
    cpu = 0.
    with ProcessPoolExecutor(workers, initializer=study.init) as pool, \
            gzip.GzipFile(str(out/"requests.csv.gz"), "xb", compresslevel=6, mtime=0) as gz, \
            io.TextIOWrapper(gz, newline="") as stream:
        for i, (block, t) in enumerate(pool.map(job, jobs)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=list(block[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(block)
            cpu += t
            if i%12==11:
                stream.flush()
                print(f"{(i+1)//12}/{DRAWS} seeds, {time.monotonic()-start:.2f}s elapsed, {cpu:.2f}s CPU",
                      flush=True)
    clock = dict(workers=workers, worker_task_cpu=cpu, elapsed=time.monotonic()-start,
                 python=platform.python_version(), platform=platform.platform(),
                 requests=len(jobs)*len(FRACTIONS)*len(ARMS))
    (out/"timing.json").write_text(json.dumps(clock, indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.out, args.workers)
