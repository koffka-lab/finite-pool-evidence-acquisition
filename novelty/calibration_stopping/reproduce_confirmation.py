#!/usr/bin/env python3
"""Regenerate the complete frozen 64-world study in an empty separate copy.

This performs new simulated paid acquisitions and takes several CPU minutes.
For a quick result replay use reproduce_saved.py instead.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from study import HERE, ROOT, file_hash, source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='A new root directory for a separate complete execution')
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        raise ValueError('Fresh-generation output directory must not exist')
    frozen = json.loads((HERE / 'protocol_frozen.json').read_text())
    if source_hashes() != frozen['source_hashes']:
        raise ValueError('Source closure differs from the frozen protocol')
    destination.mkdir(parents=True)
    for relative, expected in frozen['source_hashes'].items():
        source, target = ROOT / relative, destination / relative
        if file_hash(source) != expected:
            raise ValueError(f'Source mismatch: {relative}')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    target_here = destination / HERE.relative_to(ROOT)
    for name in ['protocol_frozen.json', 'execution_authorization.json', 'verify_saved.py', 'README.md']:
        shutil.copy2(HERE / name, target_here / name)
    print(json.dumps({'separate_execution_root': str(destination), 'worlds': 64,
                      'protocol_sha256': file_hash(target_here / 'protocol_frozen.json'),
                      'original_records_modified': False}), flush=True)
    subprocess.run([sys.executable, str(target_here / 'study.py'), 'confirmation',
                    '--workers', str(args.workers)], cwd=target_here, check=True)
    subprocess.run([sys.executable, str(target_here / 'verify_saved.py'), '--stage', 'confirmation',
                    '--deep-seed', str(frozen['config']['confirmation_seeds'][0])],
                   cwd=target_here, check=True)


if __name__ == '__main__':
    main()
