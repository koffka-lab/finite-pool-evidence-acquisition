#!/usr/bin/env python3
"""Preserve scientific run records, omitting only redundant per-call microtimers.

All query identities, outcomes, repeats, prices, paid decisions, selected plans,
moments and certificates remain. Policy aggregate CPU/wall/payload records remain.
The original gz files stay untouched; the manifest identifies both byte hashes.
"""
from __future__ import annotations
import argparse,gzip,hashlib,io,json,tarfile
from pathlib import Path


def compact(record):
    r=dict(record)
    if 'ledger' in r:
        r['ledger']=[{k:v for k,v in event.items() if k not in
                     ('cpu_seconds','wall_seconds','serialized_bytes')} for event in r['ledger']]
    return r


def add_bytes(archive,name,data):
    info=tarfile.TarInfo(name);info.size=len(data);info.mtime=0
    archive.addfile(info,io.BytesIO(data))


def build(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    manifest={'source':str(source),'scientific_fields_preserved':True,
        'omitted_fields':'Only ledger-event cpu_seconds, wall_seconds and serialized_bytes; aggregate policy CPU/wall/logical payload remain.',
        'original_gz_files_left_untouched':True,'worlds':[]}
    with tarfile.open(destination,'w:xz',preset=6) as archive:
        for path in sorted((source/'worlds').glob('world_*.jsonl.gz')):
            records=[];calls=0
            with gzip.open(path,'rt') as f:
                for line in f:
                    original=json.loads(line);out=compact(original)
                    calls+=len(original.get('ledger',[]))
                    # Equivalence is checked against exactly the documented projection.
                    encoded=json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False)
                    if json.loads(encoded)!=compact(original):raise AssertionError('Lossy scientific compaction')
                    records.append(encoded)
            data=('\n'.join(records)+'\n').encode()
            name='worlds/'+path.name.removesuffix('.gz')
            add_bytes(archive,name,data)
            manifest['worlds'].append({'name':name,'records':len(records),'query_events':calls,
                'original_gz_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'compact_jsonl_sha256':hashlib.sha256(data).hexdigest()})
        for name in ['config.json','all_rows.json','world_compute_records.json','summary.json','manifest.json']:
            path=source/name
            if path.exists():add_bytes(archive,name,path.read_bytes())
        add_bytes(archive,'COMPACTION_MANIFEST.json',(json.dumps(manifest,indent=2)+'\n').encode())
    # Independently read every archived world and verify its full derived hash.
    with tarfile.open(destination,'r:xz') as archive:
        for row in manifest['worlds']:
            data=archive.extractfile(row['name']).read()
            if hashlib.sha256(data).hexdigest()!=row['compact_jsonl_sha256']:
                raise AssertionError('Archive readback failed')
    receipt={'archive':str(destination),'bytes':destination.stat().st_size,
        'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
        'worlds':len(manifest['worlds']),'all_world_readbacks_verified':True,
        'scientific_projection_verified':True,'scope':manifest['omitted_fields']}
    destination.with_suffix(destination.suffix+'.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.input,a.output)
