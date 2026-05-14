"""Determine the actual buffer layout of 2,196,608-element chunks by examining
WHERE active values vs sentinel values sit when reshaped.
"""
import sys
import zlib
from pathlib import Path
import numpy as np

SENTINEL = 1e9


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def main(slb_path):
    p = Path(slb_path)
    data = p.read_bytes()

    # Get chunk 12 (X-COORD)
    chunks = []
    for off in find_zlib(data):
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= 1_000_000:
            chunks.append((off, d))
    chunks.sort()

    # Chunk 12 = X
    off12, d12 = chunks[12]
    arr = np.frombuffer(d12, dtype="<f8")
    print(f"Chunk 12 (X-COORD): {len(arr):,} f64")
    print(f"  range: [{arr.min():.4g}, {arr.max():.4g}]")
    sentinels = np.abs(arr) > SENTINEL
    print(f"  sentinel cells: {sentinels.sum():,}  ({100*sentinels.mean():.2f}%)")

    # Try several layouts
    layouts = [
        (32, 262, 262),
        (262, 262, 32),
        (32, 263, 261),
        (263, 263, 32),  # this won't work but let's see
    ]
    for shape in layouts:
        if np.prod(shape) != 2_196_608:
            print(f"\n  layout {shape}: PRODUCT MISMATCH ({np.prod(shape):,} != 2,196,608)")
            continue
        try:
            arr3d = arr.reshape(shape)
        except ValueError as e:
            print(f"\n  layout {shape}: {e}")
            continue
        # Check if sentinels are in a "padding" region (last layer/row)
        sent3d = sentinels.reshape(shape)
        # Count sentinels per slice along axis 0
        per_axis0 = sent3d.sum(axis=(1, 2))
        per_axis1 = sent3d.sum(axis=(0, 2))
        per_axis2 = sent3d.sum(axis=(0, 1))
        print(f"\n  layout {shape}:")
        print(f"    sentinels per axis-0 slice (first 5, last 5): {list(per_axis0[:5])} ... {list(per_axis0[-5:])}")
        print(f"    sentinels per axis-1 slice (first 5, last 5): {list(per_axis1[:5])} ... {list(per_axis1[-5:])}")
        print(f"    sentinels per axis-2 slice (first 5, last 5): {list(per_axis2[:5])} ... {list(per_axis2[-5:])}")

    # Most likely layout: (32, 262, 262) with sentinels in last slice/row/col
    # Let's verify by checking values at expected NODE positions
    # X-coords should be -6.5 to +6.5 in 261 steps
    arr3d = arr.reshape(32, 262, 262)
    print(f"\n=== Detailed layout (32, 262, 262) ===")
    print(f"arr3d[0, 0, :5]   = {arr3d[0, 0, :5]}")
    print(f"arr3d[0, 0, 256:262] = {arr3d[0, 0, 256:262]}")
    print(f"arr3d[0, 1, :5]   = {arr3d[0, 1, :5]}")
    print(f"arr3d[0, 260, :5] = {arr3d[0, 260, :5]}")
    print(f"arr3d[0, 261, :5] = {arr3d[0, 261, :5]}")
    print(f"arr3d[31, 0, :5]  = {arr3d[31, 0, :5]}")
    print(f"\narr3d[5, 130, 0:10]   = {arr3d[5, 130, 0:10]}")
    print(f"arr3d[5, 130, 130:140] = {arr3d[5, 130, 130:140]}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
