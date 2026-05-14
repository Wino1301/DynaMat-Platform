"""Extract pressure field from .adf files (Autodyn Field Output).

Per .prt file (units: mm, kg, ms => pressure in GPa):
  Eulerian: 260 x 260 x 30 = 2,028,000 cells
  Each .adf has ONE zlib chunk after 'PRESSURE' label.
  Chunk decompresses to 16,224,000 bytes = 2,028,000 f64 values.

Inactive cells carry sentinel values (~ -1.01e+20 etc.). Mask them out.

Usage:
  python extract_adf_pressure.py <file.adf>
"""
import sys
import zlib
from pathlib import Path
import numpy as np

EUL_NI, EUL_NJ, EUL_NK = 260, 260, 30  # cell counts (nodes - 1)
EUL_CELLS = EUL_NI * EUL_NJ * EUL_NK   # 2,028,000


def find_zlib_offsets(data: bytes) -> list[int]:
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0:
            return out
        out.append(i)
        i += 1


def main(argv: list[str]) -> int:
    path = Path(argv[1])
    print(f"=== {path.name} ({path.stat().st_size:,} B) ===")
    data = path.read_bytes()

    # Locate "PRESSURE" label
    pres_idx = data.find(b"PRESSURE")
    print(f"PRESSURE label at offset {pres_idx}")

    # Find first zlib chunk after label
    zoffs = find_zlib_offsets(data)
    target_offs = [o for o in zoffs if o > pres_idx]
    if not target_offs:
        print("No zlib chunk found after PRESSURE label!")
        return 1

    # Decompress (try in order until one yields the expected size)
    for off in target_offs[:5]:
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:]))
        except zlib.error:
            continue
        if len(d) == EUL_CELLS * 8:
            print(f"Decompressed at offset {off}: {len(d):,} B (matches Eulerian cells f64)")
            break
        else:
            print(f"Offset {off}: decompressed {len(d):,} B — does not match Eulerian cells (expected {EUL_CELLS*8:,}); skipping")
            continue
    else:
        print("ERROR: no chunk of correct size found")
        return 1

    arr = np.frombuffer(d, dtype="<f8")
    print(f"\nRaw f64 array: {arr.shape}, finite={np.isfinite(arr).sum():,}, nans={np.isnan(arr).sum():,}")
    print(f"  raw min={arr.min():.6g}, max={arr.max():.6g}, mean={arr.mean():.6g}")

    # Detect sentinel: values with magnitude > 1e9 (anything physically reasonable in GPa is < 1000)
    sentinel_mask = np.abs(arr) > 1e9
    print(f"  sentinel-magnitude cells (|v|>1e9):  {sentinel_mask.sum():,} ({100*sentinel_mask.mean():.2f}%)")

    # Look at unique sentinel values
    sentinels = arr[sentinel_mask]
    if sentinels.size:
        u, c = np.unique(sentinels, return_counts=True)
        order = np.argsort(-c)[:5]
        print(f"  top sentinel values:")
        for i in order:
            print(f"    {u[i]:.6g}  x{c[i]:,}")

    # Real values
    valid = ~sentinel_mask & np.isfinite(arr)
    real = arr[valid]
    print(f"\nReal pressure (post-sentinel mask): {valid.sum():,} cells ({100*valid.mean():.2f}%)")
    print(f"  min={real.min():.6g} GPa")
    print(f"  max={real.max():.6g} GPa")
    print(f"  mean={real.mean():.6g} GPa")
    print(f"  abs(max)={np.abs(real).max():.6g} GPa")

    # Distribution
    qs = np.percentile(real, [1, 5, 25, 50, 75, 95, 99])
    print(f"  percentiles 1,5,25,50,75,95,99: {[f'{q:.4g}' for q in qs]}")

    # Negative tail check (Autodyn convention: hydrodynamic compressive = positive,
    # so for impact compression we expect peaks in positive direction in this file.
    # Solid mechanics convention flips: negative = compression).
    print(f"\nSign analysis:")
    print(f"  cells with P > 0.1 GPa: {(real > 0.1).sum():,}  (hydrostatic compression in Autodyn)")
    print(f"  cells with P < -0.1 GPa: {(real < -0.1).sum():,}  (hydrostatic tension in Autodyn)")
    print(f"  cells with |P| <= 0.1 GPa: {(np.abs(real) <= 0.1).sum():,}")

    # Reshape and save
    pressure_3d = arr.reshape(EUL_NK, EUL_NJ, EUL_NI)  # try k-major first; verify with coord test
    # We'll save raw arr so user can choose ordering after coord-mesh fitting
    out_npy = path.with_suffix(".pressure.npy")
    np.save(out_npy, arr.astype(np.float32))
    print(f"\nSaved raw pressure to: {out_npy.name}  ({arr.nbytes//4:,} B as f32)")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
