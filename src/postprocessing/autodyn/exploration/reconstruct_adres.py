"""Reconstruct full Eulerian field from .adres using f32 1M-entry chunks.

Validated chunks for cycle 125 (.adres):
  idx 10: X-coord, range [-6.5, +6.5]
  idx 11: Y-coord, range [-6.5, +6.5]
  idx 14: Z-coord, range [-0.1, +1.4]
  idx 16-23: velocities and stress
  idx 26: PRESSURE
  idx 50: SOUND-SPEED

Test: scatter-plot active cells colored by PRESSURE, verify full specimen disc.
"""
import sys
import zlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def decode_chunks(data, *, min_size=500_000):
    out = []
    for off in find_zlib(data):
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= min_size:
            out.append((off, d))
    out.sort()
    return out


def main(path):
    p = Path(path)
    print(f"=== {p.name} ===")
    data = p.read_bytes()
    chunks = decode_chunks(data, min_size=500_000)
    print(f"Big chunks: {len(chunks)}")

    # Take only chunks of size 4,000,000 bytes (1M f32)
    cell_chunks = [(i, off, d) for i, (off, d) in enumerate(chunks) if len(d) == 4_000_000]
    print(f"1M-cell chunks: {len(cell_chunks)}")

    # Coord chunks: 10/11/14 by index in the FULL chunk list
    # But here we filtered, so we need to re-find them
    # Heuristic: range -6.5 to +6.5 with mean near 0 -> X or Y; range -0.1 to +1.4 -> Z
    candidates = {}
    for i, (orig_idx, off, d) in enumerate(cell_chunks):
        arr = np.frombuffer(d, dtype="<f4")
        finite = np.isfinite(arr) & (np.abs(arr) < 1e10)
        sub = arr[finite]
        if not sub.size: continue
        mn, mx, mean = float(sub.min()), float(sub.max()), float(sub.mean())
        if -6.6 <= mn <= -6.4 and 6.4 <= mx <= 6.6 and abs(mean) < 0.1:
            candidates.setdefault("XorY", []).append((orig_idx, arr, mean))
        elif -0.2 <= mn <= 0.0 and 1.3 <= mx <= 1.5:
            candidates.setdefault("Z", []).append((orig_idx, arr, mean))
        elif -10 <= mn <= 0 and 0 <= mx <= 15 and abs(mean) < 5:
            candidates.setdefault("PRESSURE", []).append((orig_idx, arr, mean))

    print(f"\nCoord candidates:")
    for kind, lst in candidates.items():
        print(f"  {kind}: {len(lst)} candidate(s)")
        for orig_idx, arr, mean in lst:
            print(f"    chunk_idx={orig_idx}, mean={mean:.4g}")

    # Pick first XorY as X, second as Y, first Z as Z
    x_arr = candidates["XorY"][0][1]
    y_arr = candidates["XorY"][1][1]
    z_arr = candidates["Z"][0][1]
    p_arr = candidates["PRESSURE"][0][1]

    n = len(x_arr)
    print(f"\nUsing chunks: X has {n:,} entries")

    # Active mask: cells where coords are finite + reasonable
    active = (np.abs(x_arr) < 1e9) & (np.abs(y_arr) < 1e9) & (np.abs(z_arr) < 1e9) & np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(z_arr)
    # Also filter cells where x=y=z=0 exactly (likely empty slots)
    nonzero = ~((x_arr == 0) & (y_arr == 0) & (z_arr == 0))
    final = active & nonzero
    print(f"Active cells: {final.sum():,} of {n:,}")
    print(f"X range: [{x_arr[final].min():.3f}, {x_arr[final].max():.3f}]")
    print(f"Y range: [{y_arr[final].min():.3f}, {y_arr[final].max():.3f}]")
    print(f"Z range: [{z_arr[final].min():.3f}, {z_arr[final].max():.3f}]")
    print(f"P range: [{p_arr[final].min():.3f}, {p_arr[final].max():.3f}]")

    # Plot scatter at z midplane
    x_a = x_arr[final]; y_a = y_arr[final]; z_a = z_arr[final]; p_a = p_arr[final]
    # Slice near z = 0.5 (middle of specimen)
    z_mid = 0.5
    mask = np.abs(z_a - z_mid) < 0.05
    print(f"\nCells near z={z_mid}: {mask.sum():,}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    sc = axs[0].scatter(x_a[mask], y_a[mask], c=p_a[mask], s=1, cmap="seismic",
                        vmin=-10, vmax=10, alpha=0.5)
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("X (mm)"); axs[0].set_ylabel("Y (mm)")
    axs[0].set_title(f"XY @ z={z_mid} ({mask.sum():,} cells)")
    plt.colorbar(sc, ax=axs[0])

    # XZ cross section near y=0
    mask2 = np.abs(y_a) < 0.05
    sc = axs[1].scatter(x_a[mask2], z_a[mask2], c=p_a[mask2], s=1, cmap="seismic",
                        vmin=-10, vmax=10, alpha=0.5)
    axs[1].set_aspect("equal")
    axs[1].set_xlabel("X (mm)"); axs[1].set_ylabel("Z (mm)")
    axs[1].set_title(f"XZ @ y=0 ({mask2.sum():,} cells)")
    plt.colorbar(sc, ax=axs[1])

    # All cells projected to XY
    sc = axs[2].scatter(x_a, y_a, c=p_a, s=0.2, cmap="seismic",
                        vmin=-10, vmax=10, alpha=0.3)
    axs[2].set_aspect("equal")
    axs[2].set_xlabel("X (mm)"); axs[2].set_ylabel("Y (mm)")
    axs[2].set_title(f"All cells projected ({final.sum():,})")
    plt.colorbar(sc, ax=axs[2])

    plt.tight_layout()
    out = Path(__file__).parent / f"{p.stem}_adres_test.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
