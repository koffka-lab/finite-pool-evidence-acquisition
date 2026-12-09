"""Lossless column codec for flat endpoint rows, with exact gzip restoration.

No score, count, clock, or IEEE-754 bit is rounded. The restored JSON and gzip
bytes must match the original checksums before the record can be used.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import struct
import zlib
import numpy as np

MAGIC = b"JPPCOL01"
PREDICTED_FIELDS = {"complete_process_seconds", "complete_elapsed_seconds", "primary_J", "step",
                    "training_cpu_seconds", "training_wall_seconds"}


def prediction(name, row, offsets):
    if name == "complete_process_seconds":
        return row["acquisition_process_seconds"] + row["new_replay_process_seconds"]
    if name == "complete_elapsed_seconds":
        return row["acquisition_elapsed_seconds"] + row["new_replay_elapsed_seconds"]
    if name == "primary_J":
        return row["expenditure"] + 10 * row["complete_process_seconds"] + 1e-6 * row["complete_logical_bytes"]
    if name == "step":
        return 1 / row["sample_L"]
    base = "new_replay_process_seconds" if name == "training_cpu_seconds" else "new_replay_elapsed_seconds"
    return row[base] + offsets[name][row["trajectory_id"]]


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def canonical_row_stream(rows):
    compressor = zlib.compressobj(level=6, wbits=31)
    parts = []
    checksum = hashlib.sha256()
    size = 0
    def feed(blob):
        nonlocal size
        checksum.update(blob)
        size += len(blob)
        produced = compressor.compress(blob)
        if produced:
            parts.append(produced)
    feed(b"[")
    for i, row in enumerate(rows):
        if i:
            feed(b",")
        feed(canonical(row))
    feed(b"]")
    parts.append(compressor.flush())
    return b"".join(parts), checksum.hexdigest(), size


def pack(path, output):
    original = Path(path).read_bytes()
    with gzip.open(path, "rt") as stream:
        rows = json.load(stream)
    recreated, raw_sha, raw_size = canonical_row_stream(rows)
    if recreated != original:
        raise ValueError("Only canonical flat endpoint JSON is supported")
    del recreated
    n = len(rows)
    chunks, columns, offset = [], [], 0
    trajectory_offsets = {name: {} for name in ("training_cpu_seconds", "training_wall_seconds")}
    for row in rows:
        for name, base in [("training_cpu_seconds", "new_replay_process_seconds"),
                           ("training_wall_seconds", "new_replay_elapsed_seconds")]:
            if name in row:
                trajectory_offsets[name].setdefault(row["trajectory_id"], row[name] - row[base])

    def append(blob):
        nonlocal offset
        descriptor = [offset, len(blob)]
        chunks.append(blob)
        offset += len(blob)
        return descriptor

    def mask(values):
        if all(values): return True
        if not any(values): return False
        return append(np.packbits(values, bitorder="little").tobytes())

    def numeric(values, dtype):
        array = np.asarray(values, dtype=dtype)
        size = array.dtype.itemsize
        unsigned = array.view(np.dtype(f"<u{size}"))
        differences = unsigned.copy()
        if n > 1:
            differences[1:] = unsigned[1:] ^ unsigned[:-1]
        blob = differences.view(np.uint8).reshape(n, size).T.tobytes()
        return {"dtype": array.dtype.str, "data": append(blob), "xor_previous": True, "byte_shuffle": True}

    for name in sorted(set().union(*(r.keys() for r in rows))):
        present = [name in row for row in rows]
        values = [row.get(name) for row in rows]
        first = canonical(values[0])
        if all(canonical(value) == first for value in values):
            columns.append({"name": name, "kind": "constant", "value": values[0], "present": mask(present)})
            continue
        actual_types = {type(value) for value in values if value is not None}
        descriptor = {"name": name, "present": mask(present)}
        if name in PREDICTED_FIELDS and actual_types == {float} and all(present) and all(v is not None for v in values):
            proposed = np.asarray([prediction(name, row, trajectory_offsets) for row in rows], dtype="<f8")
            actual = np.asarray(values, dtype="<f8")
            residual = actual.view("<u8") ^ proposed.view("<u8")
            descriptor.update(kind="predicted_float", prediction=name, **numeric(residual, "<u8"))
        elif actual_types == {float}:
            descriptor.update(kind="float", nonnull=mask([v is not None for v in values]),
                              **numeric([0. if v is None else v for v in values], "<f8"))
        elif actual_types == {int}:
            descriptor.update(kind="integer", nonnull=mask([v is not None for v in values]),
                              **numeric([0 if v is None else v for v in values], "<i8"))
        elif actual_types == {bool}:
            descriptor.update(kind="boolean", nonnull=mask([v is not None for v in values]),
                              **numeric([0 if v is None else int(v) for v in values], "u1"))
        else:
            lookup, dictionary, ids = {}, [], []
            for value in values:
                key = canonical(value)
                if key not in lookup:
                    lookup[key] = len(dictionary)
                    dictionary.append(value)
                ids.append(lookup[key])
            dtype = "u1" if len(dictionary) < 256 else "<u2" if len(dictionary) < 65536 else "<u4"
            descriptor.update(kind="dictionary", dictionary=dictionary, **numeric(ids, dtype))
        columns.append(descriptor)
    metadata = {"format": "joint-ppssl-flat-columns-v1", "rows": n, "columns": columns,
        "trajectory_offsets": trajectory_offsets,
        "original_filename": Path(path).name, "original_gzip_sha256": digest(original),
        "original_gzip_bytes": len(original), "canonical_json_sha256": raw_sha,
        "canonical_json_bytes": raw_size, "gzip_compression_level": 6,
        "encoder_zlib_runtime": zlib.ZLIB_RUNTIME_VERSION,
        "lossless": "Exact scalar types and IEEE-754 bits; original JSON and gzip checksums verified on restoration."}
    header = canonical(metadata)
    container = MAGIC + struct.pack("<Q", len(header)) + header + b"".join(chunks)
    encoded = lzma.compress(container, preset=6)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_bytes(encoded)
    del rows, chunks, columns, container, header, values, metadata
    restored, result = restore(output)
    if restored != original:
        raise AssertionError("Codec failed exact original byte reconstruction")
    return {"codec_file": str(output), "codec_bytes": len(encoded), "codec_sha256": digest(encoded),
            "original_bytes": len(original), "original_sha256": digest(original), "rows": n,
            "round_trip_bitwise_equal": True, "encoder_zlib_runtime": zlib.ZLIB_RUNTIME_VERSION}


def restore(path):
    container = lzma.decompress(Path(path).read_bytes())
    if container[:8] != MAGIC:
        raise ValueError("Unknown column codec")
    length = struct.unpack("<Q", container[8:16])[0]
    metadata = json.loads(container[16:16 + length])
    payload = memoryview(container)[16 + length:]
    n = metadata["rows"]
    rows = [{} for _ in range(n)]

    def mask(descriptor):
        if descriptor is True: return np.ones(n, dtype=bool)
        if descriptor is False: return np.zeros(n, dtype=bool)
        start, length = descriptor
        return np.unpackbits(np.frombuffer(payload[start:start + length], dtype=np.uint8), bitorder="little")[:n].astype(bool)

    def numeric(column):
        dtype = np.dtype(column["dtype"])
        width = dtype.itemsize
        start, length = column["data"]
        raw = np.frombuffer(payload[start:start + length], dtype=np.uint8).reshape(width, n).T.copy()
        differences = raw.reshape(-1).view(np.dtype(f"<u{width}"))
        values = np.bitwise_xor.accumulate(differences)
        return values.view(dtype).tolist()

    deferred = []
    for column in metadata["columns"]:
        present = mask(column["present"])
        kind = column["kind"]
        if kind == "predicted_float":
            deferred.append(column)
            continue
        if kind == "constant":
            values = [column["value"]] * n
        elif kind == "dictionary":
            values = [column["dictionary"][i] for i in numeric(column)]
        else:
            values = numeric(column)
            nonnull = mask(column["nonnull"])
            for i in range(n):
                if not nonnull[i]: values[i] = None
                elif kind == "boolean": values[i] = bool(values[i])
        for i, value in enumerate(values):
            if present[i]:
                rows[i][column["name"]] = value
    for column in deferred:
        proposed = np.asarray([prediction(column["prediction"], row, metadata["trajectory_offsets"])
                               for row in rows], dtype="<f8")
        residual = np.asarray(numeric(column), dtype="<u8")
        actual = (proposed.view("<u8") ^ residual).view("<f8").tolist()
        for i, value in enumerate(actual):
            rows[i][column["name"]] = value
    original, raw_sha, raw_size = canonical_row_stream(rows)
    if raw_sha != metadata["canonical_json_sha256"] or raw_size != metadata["canonical_json_bytes"]:
        raise ValueError("Decoded endpoint values do not match original JSON")
    if digest(original) != metadata["original_gzip_sha256"]:
        raise ValueError("Exact gzip restoration requires the recorded gzip implementation: zlib "
                         + metadata["encoder_zlib_runtime"] + "; current zlib is " + zlib.ZLIB_RUNTIME_VERSION
                         + ". Decoded JSON passed its exact checksum, but the frozen gzip bytes were not reproduced.")
    return original, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pack", "restore", "verify"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        if args.output is None: parser.error("--output is required")
        result = pack(args.input, args.output)
    else:
        data, metadata = restore(args.input)
        if args.command == "restore":
            if args.output is None: parser.error("--output is required")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(data)
        result = {"verified": True, "original_gzip_sha256": digest(data), "rows": metadata["rows"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
