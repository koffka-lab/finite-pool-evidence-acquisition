"""Partition a complete acquisition into four independently readable CSV files."""
from pathlib import Path
import argparse
import gzip
from itertools import islice
from acquire import DRAWS, METHODS, CAPS

CHUNKS = 4


def pack(source,out):
    out.mkdir(parents=True,exist_ok=False)
    size = DRAWS * len(METHODS) * len(CAPS) * 12 // CHUNKS
    with gzip.open(source/'ledgers.csv.gz','rb') as f:
        header = next(f)
        for j in range(CHUNKS):
            rows = list(islice(f,size))
            if len(rows)!=size:
                raise ValueError('Truncated records')
            dest = out/f'ledger_{j+1}.csv.gz'
            with gzip.GzipFile(str(dest),'xb',compresslevel=9,mtime=0) as gz:
                gz.write(header)
                gz.writelines(rows)
            with gzip.open(dest,'rb') as gz:
                if list(gz) != [header,*rows]:
                    raise ValueError('Compression error')
        if f.read():
            raise ValueError('Unexpected extra rows')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    pack(args.source,args.out)
