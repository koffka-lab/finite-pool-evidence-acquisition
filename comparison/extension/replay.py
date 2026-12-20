"""CPU checks and complete reacquisition, writing only to new output directories."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    ENV[name] = "1"


def run(wd, *args, capture=False):
    print(f"[{wd.name}]", *args, flush=True)
    result = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=wd,
                            env=ENV, check=True, stdout=subprocess.PIPE if capture else None)
    return result.stdout


def exact(reference, actual):
    if reference.is_dir():
        files = sorted(f.name for f in reference.iterdir())
        if not files or files != sorted(f.name for f in actual.iterdir()):
            raise ValueError(f"Inventory mismatch for {reference}")
        for name in files:
            exact(reference/name, actual/name)
    elif reference.read_bytes() != actual.read_bytes():
        raise ValueError(f"Content mismatch for {reference} and {actual}")


def history(out, fresh, jobs):
    wd = HERE/"history"
    run(wd, "gold.py", out)
    exact(wd/"results", out)


def matrix(out, fresh, jobs):
    wd = HERE/"matrix"
    run(wd, "-m", "unittest", "-v", "test_matrix", "test_tight")
    original = wd/"results"
    requests = original/"requests.csv.gz"
    if fresh:
        run(wd, "run.py", out, "--workers", jobs)
        requests = out/"requests.csv.gz"
        exact(original/"requests.csv.gz", requests)
    run(wd, "analyse_matrix.py", requests, out)
    for name in ("cells.csv", "contrasts.csv"):
        exact(original/name, out/name)
    run(wd, "scalar.py", out/"projection.csv", "--requests", requests)
    exact(original/"projection.csv", out/"projection.csv")
    if run(wd, "display.py", out, capture=True).strip() not in (wd/"section.tex").read_bytes():
        raise ValueError("Matrix table mismatch")
    run(HERE, "coordinate.py", out/"coordinate.csv", "--matrix", out/"projection.csv")
    exact(HERE/"coordinate.csv", out/"coordinate.csv")


def real(out, fresh, jobs):
    wd = HERE/"real"
    run(wd, "-m", "unittest", "-v", "test_digits")
    run(wd, "verify.py", "native", "centered")
    if fresh:
        for name in ("native", "centered"):
            opts = ["--fast-native"] if name == "native" else []
            run(wd, "digits.py", name, out/name, *opts)
            exact(wd/name, out/name)
    run(wd, "analyse.py", "--source", out if fresh else wd, out/"results")
    exact(wd/"results", out/"results")


def scalar(out, fresh, jobs):
    wd = HERE/"scalar"
    run(wd, "test_caps.py", "-v")
    run(wd, "verify_receipts.py")
    records = wd/"receipts.jsonl.xz"
    if fresh:
        run(wd, "acquire.py", "--output", out/"acquired")
        run(wd, "pack.py", out/"acquired", out/records.name)
        exact(records, out/records.name)
        records = out/records.name
        run(wd, "reacquire.py", "--output", out/"reacquired.jsonl")
        exact(wd/"reacquired.jsonl", out/"reacquired.jsonl")
    run(wd, "report.py", "--records", records, "--output", out/"results")
    exact(wd/"results", out/"results")
    if run(wd, "render.py", out/"results", capture=True).strip() != (wd/"table.tex").read_bytes().strip():
        raise ValueError("Scalar table mismatch")


def incidents(out, fresh, jobs):
    which = out.name
    wd = HERE/"incidents"/which
    run(wd, "check.py")
    run(wd, "-m", "unittest", "-v", "test_extension" if which == "est" else "test_label")
    ledger, target = ("ledgers", "results") if which == "est" else ("records", "analysis")
    if fresh:
        run(wd, "acquire.py" if which == "est" else "run.py", out/"acquired", "--workers", jobs)
        run(wd, "pack.py" if which == "est" else "package.py", out/"acquired", out/ledger)
        exact(wd/ledger, out/ledger)
    run(wd, "analyse.py", (out if fresh else wd)/ledger, out/target)
    exact(wd/target, out/target)
    if which == "est":
        simple = wd.parent/"simple"
        run(simple, "-m", "unittest", "-v", "test_simple")
        run(simple, "compare.py", out/"simple")
        exact(simple/"results", out/"simple")
    if which == "label" and run(wd, "table.py", out/target, capture=True) != (wd/"table.tex").read_bytes():
        raise ValueError("Incident labeling table mismatch")


def retune(out, fresh, jobs):
    wd = HERE/"retune"
    records = wd/"records"
    if fresh:
        run(wd, "acquire.py", out, "--workers", jobs)
        records = out
    run(wd, "verify.py", "--records", records)


PANELS = dict(history=history, matrix=matrix, retune=retune, real=real, scalar=scalar, est=incidents, label=incidents)
if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fresh", action="store_true", help="Repeat all first-stage purchases too")
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    options = parser.parse_args()
    dest = options.output.resolve()
    if dest.is_relative_to(HERE.parent):
        parser.error("Choose a destination outside comparison/")
    dest.mkdir(parents=True, exist_ok=False)
    for name in options.panels:
        PANELS[name](dest/name, options.fresh, options.workers)
        print("MATCH", name, flush=True)
