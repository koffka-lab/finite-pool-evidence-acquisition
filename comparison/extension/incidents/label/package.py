"""Bundle completed draw blocks into small, individually verifiable CSV archives."""
import argparse
import gzip
from pathlib import Path
import zlib

BOUNDARY = 16
FIRST = 881220001
NSEEDS = 64
BLOCK = 12*3*9


def read(path, open_stream=False):
    if open_stream:
        # The concurrent producer flushes after each seed. Ignore any partial last record.
        raw = zlib.decompressobj(31).decompress(path.read_bytes())
        lines = raw[:raw.rfind(b"\n")+1].splitlines(keepends=True)
    else:
        with gzip.open(path,"rb") as f:
            lines = f.readlines()
    if not lines:
        return None, {}
    header = lines.pop(0)
    completed = {}
    for i in range(0,len(lines)-BLOCK+1,BLOCK):
        block = lines[i:i+BLOCK]
        ids = set(int(s.split(b",",1)[0]) for s in block)
        if len(ids)!=1 or next(iter(ids)) in completed:
            raise ValueError("Duplicate or partial draw")
        completed[ids.pop()] = b"".join(block)
    if not open_stream and len(lines)%BLOCK:
        raise ValueError("Truncated ledger")
    return header, completed


def package(source, out, suffix=None):
    design = (source/"design.json").read_bytes()
    header, blocks = read(source/"requests.csv.gz",open_stream=suffix is not None)
    if suffix:
        if (suffix/"design.json").read_bytes()!=design:
            raise ValueError("Different producer designs")
        other_header, other = read(suffix/"requests.csv.gz")
        if other_header!=header or any(blocks[s]!=other[s] for s in blocks.keys() & other.keys()):
            raise ValueError("Different producer outputs")
        blocks.update(other)
    if sorted(blocks)!=list(range(FIRST,FIRST+NSEEDS)):
        raise ValueError("Incomplete seed list")
    out.mkdir(parents=True,exist_ok=False)
    (out/"design.json").write_bytes(design)
    for i in range(0,NSEEDS,BOUNDARY):
        with gzip.GzipFile(str(out/f"requests_{i:02}.csv.gz"),"xb",mtime=0,compresslevel=6) as f:
            f.write(header)
            for seed in range(FIRST+i,FIRST+i+BOUNDARY):
                f.write(blocks[seed])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--suffix",type=Path)
    args = parser.parse_args()
    package(args.source,args.out,args.suffix)
