#!/usr/bin/env python3
"""Lossless scientific-record archive with deduplicated shuffled NPY payloads.

The format preserves every non-NPZ file verbatim and every NPZ byte outside
its member compression streams verbatim, including force_zip64 local
headers and the entire original central directory.  A raw-deflate member
is regenerated only after packing verifies exact equality to its original
compressed bytes; unexpected encodings retain their compressed bytes.

Restoration verifies every complete original file SHA256.  Exact deflate
regeneration is pinned to the recorded zlib implementation: compatible
other versions may work, but a byte mismatch is a hard error, never silently
reported as exact restoration.  All NPY payloads are losslessly represented
regardless of zlib version.  No floating-point value is rounded or refitted.

Only archive payloads are interpreted.  Probability matrices may use a
lossless reciprocal predictor with exact modular integer residuals; its
normalization uses explicit left-to-right IEEE float64 addition.  JSON
float tokens are transposed one file at a time only when their original
decimal spelling round-trips exactly.  All source bytes are authenticated.
This tool contains no native-data/model loader and no experiment mutation.
"""
from __future__ import annotations
import argparse
import array
from collections import defaultdict
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import platform
import re
import struct
import sys
import time
import zipfile
import zlib

import numpy as np

MAGIC=b'FRESH-LOSSLESS-ARCHIVE-1\n'
FRAME=struct.Struct('<BQQ')
HEADER,ARRAY,COMPRESSED,NPZ_START,MEMBER,NPZ_END,FILE,END=range(8)
JSON_FLOATS=8
CHUNK=1024*1024
JSON_TOKEN=re.compile(rb'"(?:\\.|[^"\\])*"|(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)')


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha_bytes(value):return hashlib.sha256(value).hexdigest()


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(CHUNK),b''):h.update(block)
    return h.hexdigest()


def exact_read(stream,count):
    chunks=[];remaining=count
    while remaining:
        part=stream.read(min(remaining,CHUNK))
        if not part:raise ValueError('Truncated lossless archive')
        chunks.append(part);remaining-=len(part)
    return b''.join(chunks)


def emit(stream,kind,metadata,data=b''):
    encoded=canonical(metadata)
    stream.write(FRAME.pack(kind,len(encoded),len(data)))
    stream.write(encoded)
    if data:stream.write(data)


def update_blob_digest(digest,kind,identity,value):
    digest.update(struct.pack('<BQQ',kind,identity,len(value)));digest.update(value)


def shuffle_npy(payload):
    """Transpose bytes within fixed-width values; do not decode their values."""
    try:
        stream=io.BytesIO(payload);version=np.lib.format.read_magic(stream)
        if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
        elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
        else:return payload,0,1
        header=stream.tell();width=int(dtype.itemsize);body=payload[header:]
        if dtype.hasobject or width<=1 or len(body)%width:
            return payload,0,1
        transformed=np.frombuffer(body,np.uint8).reshape(-1,width).T.tobytes()
        return payload[:header]+transformed,header,width
    except (ValueError,EOFError):
        return payload,0,1


def unshuffle_npy(payload,header,width):
    if width==1:return payload
    body=payload[header:]
    if len(body)%width:raise ValueError('Invalid shuffled NPY body size')
    restored=np.frombuffer(body,np.uint8).reshape(width,-1).T.tobytes()
    return payload[:header]+restored


def reciprocal_prediction(scale,reference):
    prediction=scale[None,:]/reference
    total=np.zeros(len(reference),dtype=np.float64)
    # Explicit association avoids implementation-dependent reduction trees.
    for column in range(reference.shape[1]):total=total+prediction[:,column]
    return prediction/total[:,None]


def encode_array(payload,identifier,history,allow_probability_predictor):
    transformed,header,width=shuffle_npy(payload)
    metadata={'id':identifier,'header_bytes':header,'word_bytes':width}
    if not allow_probability_predictor or width!=8 or not header:return transformed,metadata
    source=io.BytesIO(payload);version=np.lib.format.read_magic(source)
    if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(source)
    else:shape,fortran,dtype=np.lib.format.read_array_header_2_0(source)
    if len(shape)!=2 or fortran or dtype.str!='<f8':return transformed,metadata
    values=np.frombuffer(payload[header:],'<f8').reshape(shape)
    if (not np.all((values>0)&(values<1))
            or not np.allclose(values.sum(1),1.,rtol=0,atol=1e-12)):
        return transformed,metadata
    key=payload[:header];best=len(zlib.compress(transformed[header:],1))
    for reference_id,reference in history[key]:
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
            scale=values[0]*reference[0]
            prediction=reciprocal_prediction(scale,reference)
        if not np.isfinite(prediction).all() or np.any(prediction<=0):continue
        difference=values.view('<u8')-prediction.view('<u8')
        zigzag=(difference<<np.uint64(1))^(np.uint64(0)-(difference>>np.uint64(63)))
        shuffled=np.frombuffer(zigzag.tobytes(),np.uint8).reshape(-1,8).T.tobytes()
        scale_bytes=scale.astype('<f8',copy=False).tobytes()
        score=len(zlib.compress(scale_bytes+shuffled,1))+32
        if score<best:
            best=score;transformed=payload[:header]+scale_bytes+shuffled
            metadata.update(predictor='reciprocal_normalized',reference_array=reference_id,
                            shape=list(shape),scale_bytes=len(scale_bytes))
    history[key].append((identifier,values));history[key]=history[key][-4:]
    return transformed,metadata


def decode_array(payload,metadata,arrays):
    header,width=metadata['header_bytes'],metadata['word_bytes']
    if 'predictor' not in metadata:return unshuffle_npy(payload,header,width)
    if metadata['predictor']!='reciprocal_normalized' or width!=8:
        raise ValueError('Unknown lossless numeric predictor')
    shape=tuple(metadata['shape']);scale_size=metadata['scale_bytes']
    scale=np.frombuffer(payload[header:header+scale_size],'<f8')
    reference=np.frombuffer(arrays[metadata['reference_array']][header:],'<f8').reshape(shape)
    prediction=reciprocal_prediction(scale,reference)
    shuffled=payload[header+scale_size:]
    words=np.frombuffer(shuffled,np.uint8).reshape(8,-1).T.copy().view('<u8').reshape(shape)
    difference=(words>>np.uint64(1))^(np.uint64(0)-(words&np.uint64(1)))
    restored=prediction.view('<u8')+difference
    return payload[:header]+restored.tobytes()


def encode_json_float_tokens(payload):
    """Replace only exactly round-tripping unquoted float literals."""
    if b'\x00' in payload:return None
    values=array.array('d')
    def replace(match):
        token=match.group(1)
        if token is not None and (b'.' in token or b'e' in token or b'E' in token):
            value=float(token)
            if repr(value).encode()==token:
                values.append(value);return b'\x00'
        return match.group(0)
    template=JSON_TOKEN.sub(replace,payload)
    if not values:return None
    if sys.byteorder!='little':values.byteswap()
    packed=np.frombuffer(values.tobytes(),np.uint8).reshape(-1,8).T.tobytes()
    return template+packed,{'template_bytes':len(template),'float_count':len(values),
                           'json_codec':'exact_python_float_repr_and_float64_byte_shuffle'}


def decode_json_float_tokens(payload,metadata):
    split=metadata['template_bytes'];count=metadata['float_count']
    template=payload[:split];body=payload[split:]
    if len(body)!=8*count:raise ValueError('Incorrect JSON float stream size')
    binary=np.frombuffer(body,np.uint8).reshape(8,-1).T.copy().tobytes()
    values=np.frombuffer(binary,'<f8');pieces=template.split(b'\x00')
    if len(pieces)!=count+1:raise ValueError('JSON literal placeholders differ')
    restored=io.BytesIO();restored.write(pieces[0])
    for value,piece in zip(values,pieces[1:]):
        restored.write(repr(float(value)).encode());restored.write(piece)
    return restored.getvalue()


def deflate(payload,level=-1):
    compressor=zlib.compressobj(level,zlib.DEFLATED,-15)
    return compressor.compress(payload)+compressor.flush()


def inventory(root,includes):
    root=Path(root).resolve();found={}
    for item in includes:
        start=root/item
        if not start.exists():raise FileNotFoundError(start)
        entries=start.rglob('*') if start.is_dir() else [start]
        for path in entries:
            if not path.is_file() or path.is_symlink():continue
            relative=path.relative_to(root)
            if '__pycache__' in relative.parts or path.suffix=='.pyc' or '.pending-' in path.name:continue
            found[str(relative)]=path
    # Place repeated text before arrays so long JSON records do not evict
    # the array dictionary between adjacent NPZ archives.
    return sorted(found.items(),key=lambda row:(row[1].suffix=='.npz',row[0]))


def source_metadata(relative,path):
    stat=path.stat()
    return {'path':relative,'bytes':stat.st_size,'sha256':file_sha(path),
            'mode':stat.st_mode&0o777,'mtime_ns':stat.st_mtime_ns}


def pack(root,includes,destination,preset=9):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    pending=destination.with_name(destination.name+'.partial')
    if pending.exists():raise FileExistsError(pending)
    sources=inventory(root,includes)
    if not sources:raise ValueError('No input files')
    npy_ids={};compression_info={};raw_ids={};blob_digest=hashlib.sha256();history=defaultdict(list)
    manifest=[];members=unique_bytes=raw_fallbacks=predicted_arrays=json_float_files=0;started=time.time()
    with pending.open('wb') as raw:
        raw.write(MAGIC)
        with lzma.LZMAFile(raw,'w',format=lzma.FORMAT_XZ,preset=preset) as output:
            emit(output,HEADER,{'format':2,'compression':'XZ/LZMA2','preset':preset,
                 'python':platform.python_version(),'numpy':np.__version__,
                 'zlib_runtime':zlib.ZLIB_RUNTIME_VERSION,'zlib_build':zlib.ZLIB_VERSION,
                 'scope':'Original file bytes; exact ZIP metadata; deduplicated byte-shuffled NPY bodies with exact integer residuals; reversible JSON float literals; no numeric changes',
                 'numeric_predictor':'IEEE float64 reciprocal normalization of an earlier saved probability matrix, with every original word recovered by exact modular integer residuals; no experiment model invocation',
                 'restore_requirement':'A deflate implementation reproducing the recorded streams; original complete-file SHA256 must match',
                 'input_count':len(sources)})
            for sequence,(relative,path) in enumerate(sources,1):
                metadata=source_metadata(relative,path);manifest.append(metadata)
                if path.suffix=='.json' and metadata['bytes']>=4096:
                    original=path.read_bytes()
                    if sha_bytes(original)!=metadata['sha256']:raise RuntimeError('JSON changed during packing')
                    encoded_json=encode_json_float_tokens(original)
                    if encoded_json is not None:
                        data,fields=encoded_json
                        if decode_json_float_tokens(data,fields)!=original:raise RuntimeError('JSON codec failed round trip')
                        emit(output,JSON_FLOATS,metadata|fields,data);json_float_files+=1
                    else:emit(output,FILE,metadata,original)
                    del original,encoded_json
                elif path.suffix!='.npz':
                    encoded=canonical(metadata)
                    output.write(FRAME.pack(FILE,len(encoded),metadata['bytes']));output.write(encoded)
                    digest=hashlib.sha256();count=0
                    with path.open('rb') as source:
                        for data in iter(lambda:source.read(CHUNK),b''):
                            output.write(data);digest.update(data);count+=len(data)
                    if count!=metadata['bytes'] or digest.hexdigest()!=metadata['sha256']:
                        raise RuntimeError('Source changed while packing: '+str(path))
                else:
                    emit(output,NPZ_START,metadata)
                    cursor=0
                    with zipfile.ZipFile(path) as archive,path.open('rb') as source:
                        infos=sorted(archive.infolist(),key=lambda i:i.header_offset)
                        for info in infos:
                            source.seek(info.header_offset);header=source.read(30)
                            if len(header)!=30 or header[:4]!=b'PK\x03\x04':raise ValueError('Unexpected ZIP local header')
                            filename_len,extra_len=struct.unpack_from('<HH',header,26)
                            body_start=info.header_offset+30+filename_len+extra_len
                            if body_start<cursor:raise ValueError('Overlapping ZIP members')
                            source.seek(cursor);gap=source.read(body_start-cursor)
                            original_compressed=source.read(info.compress_size)
                            if len(original_compressed)!=info.compress_size:raise ValueError('Truncated original ZIP member')
                            payload=archive.read(info)
                            identity=hashlib.sha256(payload).digest()
                            if identity not in npy_ids:
                                identifier=len(npy_ids);npy_ids[identity]=identifier
                                transformed,fields=encode_array(payload,identifier,history,info.filename.endswith('_Q.npy'))
                                emit(output,ARRAY,fields,transformed)
                                predicted_arrays+=int('predictor' in fields)
                                update_blob_digest(blob_digest,ARRAY,identifier,payload)
                                unique_bytes+=len(payload)
                                encoded=deflate(payload)
                                compression_info[identity]=(len(encoded),hashlib.sha256(encoded).digest())
                            identifier=npy_ids[identity]
                            expected_size,expected_hash=compression_info[identity]
                            body_hash=hashlib.sha256(original_compressed).digest()
                            member={'array_id':identifier,'compressed_bytes':info.compress_size}
                            if info.compress_type==zipfile.ZIP_DEFLATED and expected_size==info.compress_size and expected_hash==body_hash:
                                member.update(codec='deflate',level=-1)
                            elif info.compress_type==zipfile.ZIP_STORED and original_compressed==payload:
                                member.update(codec='stored')
                            else:
                                # Preserve the exact original stream for any
                                # exceptional compressor/flags, without guessing.
                                if body_hash not in raw_ids:
                                    raw_identifier=len(raw_ids);raw_ids[body_hash]=raw_identifier
                                    emit(output,COMPRESSED,{'id':raw_identifier},original_compressed)
                                    update_blob_digest(blob_digest,COMPRESSED,raw_identifier,original_compressed)
                                member.update(codec='raw',raw_id=raw_ids[body_hash]);raw_fallbacks+=1
                            emit(output,MEMBER,member,gap)
                            cursor=body_start+info.compress_size;members+=1
                        source.seek(cursor);trailer=source.read()
                    emit(output,NPZ_END,{},trailer)
                    if file_sha(path)!=metadata['sha256']:raise RuntimeError('NPZ changed while packing: '+str(path))
                if path.stat().st_size!=metadata['bytes'] or path.stat().st_mtime_ns!=metadata['mtime_ns']:
                    raise RuntimeError('Input changed during packing: '+str(path))
                if path.suffix=='.npz' or sequence%12==0:
                    print(json.dumps({'packed_files':sequence,'total_files':len(sources),'last':relative,
                        'members':members,'unique_arrays':len(npy_ids),'archive_bytes_so_far':raw.tell(),
                        'elapsed_seconds':round(time.time()-started,2)}),flush=True)
            summary={'files':manifest,'input_bytes':sum(x['bytes'] for x in manifest),
                     'file_count':len(manifest),'npz_member_count':members,'unique_array_count':len(npy_ids),
                     'unique_array_bytes':unique_bytes,'raw_fallback_members':raw_fallbacks,
                     'lossless_predicted_arrays':predicted_arrays,'json_float_files':json_float_files,
                     'raw_fallback_unique_streams':len(raw_ids),'restored_blob_stream_sha256':blob_digest.hexdigest()}
            emit(output,END,summary)
    pending.replace(destination)
    summary.update(archive_path=str(destination),archive_bytes=destination.stat().st_size,
                   archive_sha256=file_sha(destination),elapsed_seconds=time.time()-started,
                   zlib_runtime=zlib.ZLIB_RUNTIME_VERSION)
    report=destination.with_name(destination.name+'.manifest.json')
    report.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='files'},indent=2),flush=True)
    return summary


class RestoredFile:
    def __init__(self,metadata,output_root,write):
        relative=Path(metadata['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe archive path')
        self.metadata=metadata;self.digest=hashlib.sha256();self.count=0
        self.path=None;self.file=None
        if write:
            self.path=Path(output_root)/relative
            if self.path.exists():raise FileExistsError(self.path)
            self.path.parent.mkdir(parents=True,exist_ok=True)
            self.pending=self.path.with_name(self.path.name+'.restoring')
            if self.pending.exists():raise FileExistsError(self.pending)
            self.file=self.pending.open('wb')

    def append(self,data):
        self.digest.update(data);self.count+=len(data)
        if self.file is not None:self.file.write(data)

    def finish(self):
        if self.file is not None:self.file.close()
        if self.count!=self.metadata['bytes'] or self.digest.hexdigest()!=self.metadata['sha256']:
            raise ValueError('Original file bytes were not restored exactly: '+self.metadata['path']+
                             '; use the recorded zlib runtime. A partial file is never promoted.')
        if self.path is not None:
            self.pending.replace(self.path);os.chmod(self.path,self.metadata['mode'])
            os.utime(self.path,ns=(self.metadata['mtime_ns'],self.metadata['mtime_ns']))
        return {'path':self.metadata['path'],'bytes':self.count,'sha256':self.digest.hexdigest()}


def restore(archive_path,output_root=None,selected=None,report_path=None):
    archive_path=Path(archive_path);arrays=[];compressed=[];blob_digest=hashlib.sha256()
    current=None;verified=[];header=None;ending=None;started=time.time()
    selection=None if selected is None else set(selected)
    with archive_path.open('rb') as raw:
        if exact_read(raw,len(MAGIC))!=MAGIC:raise ValueError('Unknown lossless archive format')
        with lzma.LZMAFile(raw,'r') as stream:
            while True:
                marker=stream.read(FRAME.size)
                if not marker:break
                if len(marker)!=FRAME.size:raise ValueError('Truncated frame header')
                kind,meta_size,data_size=FRAME.unpack(marker)
                if meta_size>16*1024*1024:raise ValueError('Oversized record metadata')
                metadata=json.loads(exact_read(stream,meta_size))
                if kind==FILE:
                    if current is not None:raise ValueError('Nested original files')
                    write=output_root is not None and (selection is None or metadata['path'] in selection)
                    target=RestoredFile(metadata,output_root,write);remaining=data_size
                    while remaining:
                        data=exact_read(stream,min(remaining,CHUNK));target.append(data);remaining-=len(data)
                    verified.append(target.finish())
                    if len(verified)%12==0:print(json.dumps({'verified_files':len(verified),'last':metadata['path']}),flush=True)
                    continue
                data=exact_read(stream,data_size)
                if kind==HEADER:
                    if header is not None or metadata.get('format') not in (1,2):raise ValueError('Invalid header')
                    header=metadata
                    if metadata['zlib_runtime']!=zlib.ZLIB_RUNTIME_VERSION:
                        print(json.dumps({'warning':'Different zlib runtime; complete-file equality remains mandatory',
                            'recorded':metadata['zlib_runtime'],'current':zlib.ZLIB_RUNTIME_VERSION}),flush=True)
                elif kind==ARRAY:
                    if metadata['id']!=len(arrays):raise ValueError('Array identifiers are not sequential')
                    payload=decode_array(data,metadata,arrays)
                    arrays.append(payload);update_blob_digest(blob_digest,ARRAY,metadata['id'],payload)
                elif kind==COMPRESSED:
                    if metadata['id']!=len(compressed):raise ValueError('Compressed identifiers are not sequential')
                    compressed.append(data);update_blob_digest(blob_digest,COMPRESSED,metadata['id'],data)
                elif kind==JSON_FLOATS:
                    if current is not None:raise ValueError('JSON file nested in NPZ')
                    write=output_root is not None and (selection is None or metadata['path'] in selection)
                    target=RestoredFile(metadata,output_root,write)
                    target.append(decode_json_float_tokens(data,metadata));verified.append(target.finish())
                    if len(verified)%12==0:print(json.dumps({'verified_files':len(verified),'last':metadata['path']}),flush=True)
                elif kind==NPZ_START:
                    if current is not None:raise ValueError('Nested NPZ archives')
                    write=output_root is not None and (selection is None or metadata['path'] in selection)
                    current=RestoredFile(metadata,output_root,write)
                elif kind==MEMBER:
                    if current is None:raise ValueError('ZIP member outside NPZ')
                    current.append(data)
                    payload=arrays[metadata['array_id']]
                    if metadata['codec']=='deflate':body=deflate(payload,metadata['level'])
                    elif metadata['codec']=='stored':body=payload
                    elif metadata['codec']=='raw':body=compressed[metadata['raw_id']]
                    else:raise ValueError('Unknown member codec')
                    if len(body)!=metadata['compressed_bytes']:
                        raise ValueError('Original deflate size differs; exact restoration needs compatible zlib')
                    current.append(body)
                elif kind==NPZ_END:
                    if current is None:raise ValueError('NPZ trailer without archive')
                    current.append(data);verified.append(current.finish());current=None
                    print(json.dumps({'verified_files':len(verified),'last':verified[-1]['path'],
                        'elapsed_seconds':round(time.time()-started,2)}),flush=True)
                elif kind==END:
                    ending=metadata
                    if current is not None:raise ValueError('Unfinished NPZ')
                    if blob_digest.hexdigest()!=metadata['restored_blob_stream_sha256']:
                        raise ValueError('Original NPY/compressed payload checksum mismatch')
                    expected=[{k:r[k] for k in ('path','bytes','sha256')} for r in metadata['files']]
                    if verified!=expected:raise ValueError('Original file manifest differs')
                    if len(arrays)!=metadata['unique_array_count']:raise ValueError('Missing arrays')
                else:raise ValueError('Unknown archive record')
    if ending is None or header is None or current is not None:raise ValueError('Incomplete archive')
    report={'status':'pass','scope':'Every original file reconstructed byte for byte and SHA256 verified',
            'archive_path':str(archive_path),'archive_sha256':file_sha(archive_path),
            'archive_bytes':archive_path.stat().st_size,'verified_files':verified,
            'verified_file_count':len(verified),'npz_member_count':ending['npz_member_count'],
            'unique_array_count':len(arrays),'original_bytes':ending['input_bytes'],
            'recorded_zlib_runtime':header['zlib_runtime'],'restoration_zlib_runtime':zlib.ZLIB_RUNTIME_VERSION,
            'restored_to':None if output_root is None else str(output_root),
            'elapsed_seconds':time.time()-started}
    if report_path:Path(report_path).write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='verified_files'},indent=2),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    packing=sub.add_parser('pack');packing.add_argument('--root',required=True)
    packing.add_argument('--include',action='append',required=True)
    packing.add_argument('--output',required=True);packing.add_argument('--preset',type=int,default=9,choices=range(10))
    for action in ('verify','restore'):
        command=sub.add_parser(action);command.add_argument('--archive',required=True)
        command.add_argument('--report');command.add_argument('--select',action='append')
        if action=='restore':command.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.action=='pack':pack(args.root,args.include,args.output,args.preset)
    else:restore(args.archive,getattr(args,'output',None),args.select,args.report)


if __name__=='__main__':main()
