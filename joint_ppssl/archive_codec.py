"""Lossless binary representations of nested paid receipts and saved arrays.

The scientific records are never rounded or recomputed. Restoration checks the
original JSONL/NPZ byte checksum. Scalar types and IEEE floating-point bits are
preserved. The unchanged scientific auditor consumes restored standard files.
"""
from __future__ import annotations
import argparse
from array import array
import hashlib
import io
import json
import lzma
from pathlib import Path
import struct
import numpy as np

MAGIC = b"JPPARCH1"


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def varint(value, out):
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)


def shuffle(values):
    original = np.asarray(values, dtype="<f8").view("<u8")
    residual = original.copy()
    residual[1:] = original[1:] ^ original[:-1]
    return residual.view(np.uint8).reshape(-1, 8).T.tobytes()


def unshuffle(blob, count):
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(8, count).T.copy()
    residual = raw.reshape(-1).view("<u8")
    return np.bitwise_xor.accumulate(residual).view("<f8")


def save_container(metadata, chunks, output):
    header = canonical(metadata)
    compressor = lzma.LZMACompressor(preset=6)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        stream.write(compressor.compress(MAGIC + struct.pack("<Q", len(header)) + header))
        for chunk in chunks:
            stream.write(compressor.compress(chunk))
        stream.write(compressor.flush())


def read_container(path):
    raw = lzma.decompress(Path(path).read_bytes())
    if raw[:8] != MAGIC:
        raise ValueError("Unknown archive encoding")
    length = struct.unpack("<Q", raw[8:16])[0]
    metadata = json.loads(raw[16:16 + length])
    return metadata, memoryview(raw)[16 + length:]


def pack_receipts(path, output):
    path = Path(path)
    structure = bytearray()
    strings, string_index, schemas, schema_index = [], {}, [], {}
    numbers, number_index, number_paths = [], {}, []
    integers, integer_index, integer_paths = [], {}, []

    def intern(value):
        if value not in string_index:
            string_index[value] = len(strings)
            strings.append(value)
        return string_index[value]

    def encode(value, location):
        if value is None:
            structure.append(0)
        elif type(value) is bool:
            structure.append(2 if value else 1)
        elif type(value) is int:
            structure.append(3)
            if location not in integer_index:
                integer_index[location] = len(integers)
                integer_paths.append(location)
                integers.append(array("q"))
            bucket = integer_index[location]
            varint(bucket, structure)
            integers[bucket].append(value)
        elif type(value) is float:
            structure.append(4)
            if location not in number_index:
                number_index[location] = len(numbers)
                number_paths.append(location)
                numbers.append(array("d"))
            bucket = number_index[location]
            varint(bucket, structure)
            numbers[bucket].append(value)
        elif type(value) is str:
            structure.append(5)
            varint(intern(value), structure)
        elif type(value) is list:
            structure.append(6)
            varint(len(value), structure)
            for item in value:
                encode(item, location + "/*")
        elif type(value) is dict:
            structure.append(7)
            keys = tuple(sorted(value))
            if keys not in schema_index:
                schema_index[keys] = len(schemas)
                schemas.append([intern(k) for k in keys])
            varint(schema_index[keys], structure)
            for key in keys:
                encode(value[key], location + "/" + key)
        else:
            raise TypeError(type(value))

    raw_sha = hashlib.sha256()
    rows = 0
    with lzma.open(path, "rb") as stream:
        for line in stream:
            value = json.loads(line)
            if canonical(value) + b"\n" != line:
                raise ValueError("Receipt JSONL is not canonical")
            raw_sha.update(line)
            encode(value, "")
            rows += 1
    integer_chunks, integer_descriptors = [], []
    for values in integers:
        lo, hi = min(values), max(values)
        dtype = "u1" if lo >= 0 and hi < 256 else "<u2" if lo >= 0 and hi < 65536 else "<i8"
        original = np.asarray(values, dtype=dtype)
        width = original.dtype.itemsize
        bits = original.view(np.dtype(f"<u{width}"))
        residual = bits.copy()
        residual[1:] = bits[1:] ^ bits[:-1]
        integer_chunks.append(residual.view(np.uint8).reshape(-1, width).T.tobytes())
        integer_descriptors.append({"count": len(values), "dtype": original.dtype.str})
    metadata = {"kind": "receipts", "rows": rows, "strings": strings, "schemas": schemas,
                "structure_bytes": len(structure), "float_paths": number_paths,
                "float_counts": [len(v) for v in numbers], "canonical_jsonl_sha256": raw_sha.hexdigest(),
                "integer_columns": True, "integer_paths": integer_paths, "integers": integer_descriptors,
                "original_filename": path.name, "original_sha256": digest(path.read_bytes()),
                "original_bytes": path.stat().st_size, "lzma_preset": 6}
    save_container(metadata, [structure] + [shuffle(v) for v in numbers] + integer_chunks, output)
    return {"rows": rows, "float_count": sum(map(len, numbers)), "structure_bytes": len(structure)}


def restore_receipts(metadata, payload, output):
    length = metadata["structure_bytes"]
    structure = payload[:length]
    numbers = []
    for count in metadata["float_counts"]:
        numbers.append(unshuffle(payload[length:length + count * 8], count))
        length += count * 8
    integers = []
    for item in metadata.get("integers", []):
        dtype = np.dtype(item["dtype"])
        count, width = item["count"], dtype.itemsize
        raw = np.frombuffer(payload[length:length + count * width], dtype=np.uint8).reshape(width, count).T.copy()
        residual = raw.reshape(-1).view(np.dtype(f"<u{width}"))
        integers.append(np.bitwise_xor.accumulate(residual).view(dtype))
        length += count * width
    assert length == len(payload)
    positions = [0] * len(numbers)
    integer_positions = [0] * len(integers)
    at = 0

    def read_int():
        nonlocal at
        number, shift = 0, 0
        while True:
            byte = structure[at]
            at += 1
            number |= (byte & 127) << shift
            if byte < 128:
                return number
            shift += 7

    def decode():
        nonlocal at
        kind = structure[at]
        at += 1
        if kind == 0: return None
        if kind == 1: return False
        if kind == 2: return True
        if kind == 3:
            if metadata.get("integer_columns"):
                bucket = read_int()
                value = int(integers[bucket][integer_positions[bucket]])
                integer_positions[bucket] += 1
                return value
            value = read_int()
            return value // 2 if not value & 1 else -(value // 2) - 1
        if kind == 4:
            bucket = read_int()
            value = float(numbers[bucket][positions[bucket]])
            positions[bucket] += 1
            return value
        if kind == 5: return metadata["strings"][read_int()]
        if kind == 6: return [decode() for _ in range(read_int())]
        if kind == 7:
            keys = metadata["schemas"][read_int()]
            return {metadata["strings"][key]: decode() for key in keys}
        raise ValueError("Unknown JSON token")

    raw_sha = hashlib.sha256()
    with lzma.open(output, "wb", preset=metadata["lzma_preset"]) as stream:
        for _ in range(metadata["rows"]):
            line = canonical(decode()) + b"\n"
            raw_sha.update(line)
            stream.write(line)
    assert at == len(structure) and positions == metadata["float_counts"]
    assert integer_positions == [d["count"] for d in metadata.get("integers", [])]
    if raw_sha.hexdigest() != metadata["canonical_jsonl_sha256"]:
        raise ValueError("Restored paid observations/clock JSON differs")


def pack_models(path, output):
    path = Path(path)
    descriptors, chunks = [], []
    with np.load(path, allow_pickle=False) as saved:
        for name in saved.files:
            value = saved[name]
            assert value.dtype == np.dtype("float64") and value.flags.c_contiguous
            descriptors.append({"name": name, "shape": value.shape, "count": value.size,
                                "coefficient_bytes_sha256": digest(value.tobytes())})
            encoded = value.copy()
            predicted = -np.sum(value[:-1], axis=0)
            encoded[-1].view("<u8")[:] ^= predicted.view("<u8")
            chunks.append(encoded.reshape(-1))
    payload = shuffle(np.concatenate(chunks))
    metadata = {"kind": "models", "models": descriptors, "dtype": "<f8",
                "float_count": sum(d["count"] for d in descriptors),
                "last_row_prediction": "negative_numpy_sum_of_preceding_rows_with_exact_xor_residual",
                "original_filename": path.name, "original_sha256": digest(path.read_bytes()),
                "original_bytes": path.stat().st_size, "numpy_version": np.__version__}
    save_container(metadata, [payload], output)
    return {"models": len(descriptors), "coefficients": metadata["float_count"]}


def restore_models(metadata, payload, output):
    values = unshuffle(payload, metadata["float_count"])
    models, offset = {}, 0
    for model in metadata["models"]:
        value = values[offset:offset + model["count"]].reshape(model["shape"]).copy()
        if metadata.get("last_row_prediction"):
            predicted = -np.sum(value[:-1], axis=0)
            value[-1].view("<u8")[:] ^= predicted.view("<u8")
        if digest(value.tobytes()) != model["coefficient_bytes_sha256"]:
            raise ValueError("Saved coefficient bits changed")
        models[model["name"]] = value
        offset += model["count"]
    with Path(output).open("wb") as stream:
        np.savez_compressed(stream, **models)


def restore(path, output):
    metadata, payload = read_container(path)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if metadata["kind"] == "receipts":
        restore_receipts(metadata, payload, output)
    elif metadata["kind"] == "models":
        restore_models(metadata, payload, output)
    else:
        raise ValueError("Unknown archive kind")
    if digest(output.read_bytes()) != metadata["original_sha256"]:
        raise ValueError("Original compressed file checksum was not restored")
    return {"verified": True, "original_filename": metadata["original_filename"],
            "original_sha256": metadata["original_sha256"], "bytes": metadata["original_bytes"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pack-receipts", "pack-models", "restore"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "restore":
        result = restore(args.input, args.output)
    else:
        result = (pack_receipts if args.command == "pack-receipts" else pack_models)(args.input, args.output)
        result.update(codec_file=str(args.output), codec_bytes=args.output.stat().st_size,
                      codec_sha256=digest(args.output.read_bytes()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
