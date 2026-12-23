#!/usr/bin/env python3
"""Unpack bundle.dat into a destination directory (no key required)."""
import io
import sys
import tarfile
import zlib
from pathlib import Path

def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "./source")
    bundle = Path("bundle.dat")
    if not bundle.exists():
        raise SystemExit(f"Not found: {bundle}")

    obf = bundle.read_bytes()
    mask = bytes((i * 73 + 41) & 0xFF for i in range(256))
    compressed = bytes((b ^ mask[i & 0xFF]) for i, b in enumerate(obf))
    raw = zlib.decompress(compressed)

    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
        tf.extractall(out_dir)
    print(f"Unpacked into {out_dir}")

if __name__ == "__main__":
    main()
