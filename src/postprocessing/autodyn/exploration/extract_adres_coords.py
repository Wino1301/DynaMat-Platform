"""Extract the node coordinate array from _0.adres_base and verify its structure.

If 26,687,544 B = 2,223,962 nodes x 3 x f32 = full Eulerian (261x261x31) + Flyer (101x101x11) node grid,
we should see two distinct mesh regions in the coords.
"""
import sys
import zlib
import struct
import gc
from pathlib import Path

import numpy as np


EUL_NODES_IJK = (261, 261, 31)
FLY_NODES_IJK = (101, 101, 11)
EUL_N = 261 * 261 * 31  # 2,111,751
FLY_N = 101 * 101 * 11  # 112,211
TOTAL = EUL_N + FLY_N   # 2,223,962


def main(path):
    p = Path(path)
    data = p.read_bytes()
    # Find the first big chunk (the only real one)
    i = 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0:
            print("no zlib magic found")
            return 1
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[i:i + 50_000_000]))
        except zlib.error:
            i += 1
            continue
        if len(d) > 1_000_000:
            print(f"Got chunk at offset {i:,}, decompressed {len(d):,} B")
            break
        i += 1

    del data
    gc.collect()

    expected = TOTAL * 3 * 4
    if len(d) != expected:
        print(f"WARNING: size {len(d):,} != expected {expected:,} ({TOTAL} nodes x 3 x f32)")
        # Still try
    arr = np.frombuffer(d, dtype="<f4")
    print(f"\nDecompressed array: {len(arr):,} float32 values")
    print(f"Reshape candidates:")
    print(f"  (2,223,962, 3) = total nodes xyz: {len(arr) % 3 == 0 and len(arr)//3 == TOTAL}")
    print(f"  (2,111,751, 3) = Eulerian-only:   {len(arr) // 3 == EUL_N}")

    if len(arr) // 3 == TOTAL:
        coords = arr.reshape(TOTAL, 3)
        # Sentinel mask
        SENTINEL = 1e10
        mag = np.max(np.abs(coords), axis=1)
        active = mag < SENTINEL
        n_active = int(active.sum())
        n_sentinel = TOTAL - n_active
        print(f"\nSentinel analysis:")
        print(f"  Total nodes:    {TOTAL:,}")
        print(f"  Active (real):  {n_active:,}  ({100*n_active/TOTAL:.2f}%)")
        print(f"  Sentinel:       {n_sentinel:,}")
        print(f"  Active count vs Eulerian nodes (2,111,751): diff = {n_active - EUL_N:+,}")
        print(f"  Active count vs Flyer nodes (112,211):       diff = {n_active - FLY_N:+,}")
        print(f"  Active count vs 1,000,000:                   diff = {n_active - 1_000_000:+,}")

        # Find first and last active indices
        first_active = int(np.argmax(active))
        last_active = TOTAL - int(np.argmax(active[::-1])) - 1
        print(f"\n  First active node index: {first_active:,}")
        print(f"  Last active node index:  {last_active:,}")
        print(f"  Active span:             {last_active - first_active + 1:,}")

        # Real-coord stats (sentinel-filtered)
        real = coords[active]
        print(f"\n=== Real coordinates (sentinel-filtered, {n_active:,} nodes) ===")
        print(f"  X: {real[:,0].min():.6g} .. {real[:,0].max():.6g}")
        print(f"  Y: {real[:,1].min():.6g} .. {real[:,1].max():.6g}")
        print(f"  Z: {real[:,2].min():.6g} .. {real[:,2].max():.6g}")
        ux = np.unique(np.round(real[:,0], 4))
        uy = np.unique(np.round(real[:,1], 4))
        uz = np.unique(np.round(real[:,2], 4))
        print(f"  Distinct X: {len(ux):,}, Y: {len(uy):,}, Z: {len(uz):,}")
        print(f"  X spacing min/median/max: {np.diff(ux).min():.5g} / {np.median(np.diff(ux)):.5g} / {np.diff(ux).max():.5g}")
        print(f"  Y spacing min/median/max: {np.diff(uy).min():.5g} / {np.median(np.diff(uy)):.5g} / {np.diff(uy).max():.5g}")
        print(f"  Z spacing min/median/max: {np.diff(uz).min():.5g} / {np.median(np.diff(uz)):.5g} / {np.diff(uz).max():.5g}")
        print(f"  Implied structured-grid size: {len(ux)} x {len(uy)} x {len(uz)} = {len(ux)*len(uy)*len(uz):,}")

        # Save (absolute path)
        out = p.resolve().parent / "node_coords_f32.npy"
        np.save(out, coords)
        active_out = p.resolve().parent / "node_active_mask.npy"
        np.save(active_out, active)
        print(f"\nSaved coords: {out}")
        print(f"Saved active mask: {active_out}")
        return 0

    # Fallback: try other groupings
    print(f"\nLength factorizations:")
    for d3 in [3]:
        n = len(arr) // d3
        if len(arr) % d3 == 0:
            print(f"  /3 = {n:,} (xyz triples)")

    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
