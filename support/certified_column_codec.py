#!/usr/bin/env python3
"""Losslessly column-pack canonical scientific JSONL, preserving all member bytes.

No scientific fields are dropped. A JSONL member is rewritten only after exact
round-trip verification. Primitive leaves are grouped by structural path; the
original list/dictionary skeleton is retained. The existing scientific codec
reversibly transposes exact float tokens. Restore verifies every original member
SHA256. Tar container headers are outside this member-restoration contract.
"""
import argparse, hashlib, importlib.util, json, lzma, struct, tarfile, time
from pathlib import Path
MAGIC=b'CERTIFIED-COLUMNS-JSONL-1\n'; FRAME=struct.Struct('<QQ')
def dump(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def module(path):
 spec=importlib.util.spec_from_file_location('base_codec',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def column_encode(original,c):
 columns={}
 def visit(x,p=()):
  if isinstance(x,dict):return {k:visit(v,p+(k,)) for k,v in x.items()}
  if isinstance(x,list):return [visit(v,p+(None,)) for v in x]
  columns.setdefault(p,[]).append(x);return None
 roots=[visit(json.loads(line)) for line in original.splitlines()]
 payload=dump([roots,[[p,v] for p,v in columns.items()]])
 transformed=c.encode_json_float_tokens(payload)
 if transformed is None:return payload,{'float_fields':None}
 encoded,fields=transformed;return encoded,{'float_fields':fields}

def column_decode(payload,fields,c):
 if fields['float_fields'] is not None:payload=c.decode_json_float_tokens(payload,fields['float_fields'])
 skeleton,columns=json.loads(payload);iters={tuple(p):iter(values) for p,values in columns}
 def visit(x,p=()):
  if isinstance(x,dict):return {k:visit(v,p+(k,)) for k,v in x.items()}
  if isinstance(x,list):return [visit(v,p+(None,)) for v in x]
  if x is not None:raise ValueError('Invalid primitive skeleton')
  return next(iters[p])
 restored=b''.join(dump(visit(root))+b'\n' for root in skeleton)
 sentinel=object()
 if any(next(values,sentinel) is not sentinel for values in iters.values()):raise ValueError('Unconsumed column values')
 return restored

def pack(source,destination,codec,preset=6):
 c=module(codec);source=Path(source);destination=Path(destination);assert not destination.exists();started=time.time();manifest=[]
 with destination.open('wb') as raw:
  raw.write(MAGIC)
  with lzma.LZMAFile(raw,'w',preset=preset) as out,tarfile.open(source,'r|xz') as archive:
   for member in archive:
    if not member.isfile():raise ValueError('Only file tar members are supported')
    original=archive.extractfile(member).read()
    meta={'path':member.name,'bytes':len(original),'sha256':sha(original),'mode':'raw'}
    if member.name.endswith('.jsonl'):
     payload,fields=column_encode(original,c)
     if column_decode(payload,fields,c)!=original:raise ValueError('Original JSONL byte round trip failed')
     meta.update(mode='columns_jsonl',**fields)
    else:payload=original
    encoded=dump(meta);out.write(FRAME.pack(len(encoded),len(payload)));out.write(encoded);out.write(payload)
    manifest.append({k:meta[k] for k in ('path','bytes','sha256')})
    if len(manifest)%4==0:print(json.dumps({'packed_members':len(manifest),'archive_bytes_so_far':raw.tell(),'elapsed_seconds':time.time()-started}),flush=True)
    del payload,original
   out.write(FRAME.pack(0,0))
 receipt={'archive':str(destination),'archive_bytes':destination.stat().st_size,'archive_sha256':c.file_sha(destination),'source_archive':str(source),'source_archive_sha256':c.file_sha(source),'original_members':manifest,'member_count':len(manifest),'scope':'Every original scientific tar member restored byte for byte; no retained field omitted. Original scientific-projection omissions remain unchanged. Tar framing bytes are not preserved.','preset':preset,'base_codec_sha256':c.file_sha(codec),'column_codec_sha256':c.file_sha(__file__),'elapsed_seconds':time.time()-started}
 Path(str(destination)+'.pack.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt

def restore(source,output,codec):
 c=module(codec);source=Path(source);output=Path(output);started=time.time();verified=[]
 with source.open('rb') as raw:
  if raw.read(len(MAGIC))!=MAGIC:raise ValueError('Invalid archive magic')
  with lzma.LZMAFile(raw,'r') as stream:
   while True:
    marker=stream.read(FRAME.size)
    if len(marker)!=FRAME.size:raise ValueError('Truncated frame')
    nmeta,ndata=FRAME.unpack(marker)
    if not nmeta and not ndata:break
    if nmeta>16777216:raise ValueError('Oversized metadata')
    metadata=json.loads(c.exact_read(stream,nmeta));payload=c.exact_read(stream,ndata)
    original=column_decode(payload,metadata,c) if metadata['mode']=='columns_jsonl' else payload
    if len(original)!=metadata['bytes'] or sha(original)!=metadata['sha256']:raise ValueError('Original member hash mismatch: '+metadata['path'])
    relative=Path(metadata['path'])
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe path')
    target=output/relative;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError(target)
    target.write_bytes(original);verified.append({k:metadata[k] for k in ('path','bytes','sha256')})
    if len(verified)%8==0:print(json.dumps({'verified_members':len(verified),'elapsed_seconds':time.time()-started}),flush=True)
    del payload,original
   if stream.read(1):raise ValueError('Trailing payload')
 expected=json.loads(Path(str(source)+'.pack.json').read_text())
 if verified!=expected['original_members']:raise ValueError('Original tar member manifest mismatch')
 result={'status':'pass','archive':str(source),'archive_bytes':source.stat().st_size,'archive_sha256':c.file_sha(source),'verified_member_count':len(verified),'verified_original_members':verified,'original_member_bytes':sum(x['bytes'] for x in verified),'restored_to':str(output),'scope':expected['scope'],'elapsed_seconds':time.time()-started}
 Path(str(source)+'.restore.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='verified_original_members'},indent=2),flush=True)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['pack','restore','pack_verify']);p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--codec',required=True);p.add_argument('--restore-dir');p.add_argument('--preset',type=int,default=6);a=p.parse_args()
 if a.mode in ('pack','pack_verify'):pack(a.source,a.output,a.codec,a.preset)
 if a.mode=='restore':restore(a.source,a.output,a.codec)
 if a.mode=='pack_verify':
  if not a.restore_dir:raise ValueError('pack_verify requires --restore-dir')
  restore(a.output,a.restore_dir,a.codec)
if __name__=='__main__':main()
