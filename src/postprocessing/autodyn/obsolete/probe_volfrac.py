"""Probe parts.slb_eulerianme to identify the volume-fraction chunks and
determine their layout vs the (260, 260, 30) cell grid we need to write.

We expect 4 materials => 4 volume-fraction chunks. Each VolFrac value is in
[0,1] with sentinel ~ 1e+11 for inactive cells.
"""
import sys
import zlib
from pathlib import Path
import numpy as np

NI, NJ, NK = 260, 260, 30  # cells
NI_N, NJ_N, NK_N = 261, 261, 31  # nodes
N_CELLS = NI * NJ * NK
N_NODES = NI_N * NJ_N * NK_N
SENTINEL = 1e9


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def main(slb_path):
    p = Path(slb_path)
    print(f"=== {p.name} ({p.stat().st_size:,} B) ===\n")
    data = p.read_bytes()
    zoffs = find_zlib(data)
    print(f"zlib candidates: {len(zoffs)}")

    chunks = []
    for off in zoffs:
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= 1_000_000:
            chunks.append((off, d))
    chunks.sort()
    print(f"Big chunks: {len(chunks)}\n")

    # Find VolFrac-like chunks: f64, range [0, 1.001], mean small (sparse)
    print(f"{'#':>3}  {'offset':>10}  {'n_f64':>10}  {'min':>9}  {'max':>9}  {'mean':>9}  {'active':>10}  {'note'}")
    print("-" * 120)
    volfrac_chunks = []
    for i, (off, d) in enumerate(chunks):
        n = len(d) // 8
        arr = np.frombuffer(d[:n*8], dtype="<f8")
        mask = np.abs(arr) < SENTINEL
        sub = arr[mask]
        if len(sub) < 100:
            continue
        mn, mx, mean_v = float(sub.min()), float(sub.max()), float(sub.mean())
        active = int(mask.sum())
        is_volfrac = 0 <= mn and mx <= 1.001 and 0.001 < mean_v < 0.5
        note = "<<< VolFrac" if is_volfrac else ""
        if is_volfrac:
            volfrac_chunks.append((i, off, arr))
        if is_volfrac or i < 25:
            print(f"{i:>3}  {off:>10,}  {n:>10,}  {mn:>9.4g}  {mx:>9.4g}  {mean_v:>9.4g}  {active:>10,}  {note}")

    print(f"\nFound {len(volfrac_chunks)} volume-fraction chunks")
    if not volfrac_chunks:
        return 1

    # Stack and analyze
    arrays = [a for _, _, a in volfrac_chunks]
    n_total = len(arrays[0])
    print(f"\nVolFrac chunk size: {n_total:,} f64")
    print(f"  matches CELL count (260*260*30 = {N_CELLS:,})? {n_total == N_CELLS}")
    print(f"  matches NODE count (261*261*31 = {N_NODES:,})? {n_total == N_NODES}")
    print(f"  larger? padded by {n_total - N_CELLS:,} cells / {n_total - N_NODES:,} nodes")

    # Build active mask: cells where any material has finite fraction
    stacked = np.stack(arrays)  # (n_mat, n_total)
    finite = np.abs(stacked) < SENTINEL
    valid_per_cell = np.all(finite, axis=0)
    print(f"\nCells with all-finite VolFrac: {valid_per_cell.sum():,}")

    # Sum-of-fractions per cell (should be ~1 for filled cells, 0 for void)
    sum_vf = np.where(valid_per_cell, stacked.sum(axis=0), np.nan)
    finite_sum = sum_vf[~np.isnan(sum_vf)]
    print(f"Sum-of-fractions: min={finite_sum.min():.4g}, max={finite_sum.max():.4g}, mean={finite_sum.mean():.4g}")
    print(f"  cells with sum > 0.001 (has material): {(sum_vf > 0.001).sum():,}")
    print(f"  cells with sum > 0.99 (full):           {(sum_vf > 0.99).sum():,}")

    # Try to align with cell or node grid
    # If first 2,028,000 entries reshape to (30, 260, 260) and look like a lattice,
    # they're cell-centered with C-order (i fast).
    if n_total >= N_CELLS:
        sl = stacked[:, :N_CELLS].sum(axis=0)  # total fraction per cell
        sl = np.where(np.abs(sl) > SENTINEL, np.nan, sl)
        sl3d = sl.reshape(NK, NJ, NI)
        # Plot a midplane slice of total fraction
        try:
            import matplotlib.pyplot as plt
            fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
            for ax, k_idx, title in [
                (axs[0], NK // 2, f"k={NK//2} (z=mid)"),
                (axs[1], 5,        "k=5 (z=low)"),
                (axs[2], NK - 5,   f"k={NK-5} (z=high)"),
            ]:
                im = ax.imshow(sl3d[k_idx], origin="lower", cmap="viridis", vmin=0, vmax=1)
                ax.set_title(f"Sum-of-VolFrac (first {N_CELLS:,} as cells, {title})")
                plt.colorbar(im, ax=ax)
            plt.tight_layout()
            out = p.parent / "volfrac_cells_test.png"
            plt.savefig(out, dpi=110, bbox_inches="tight")
            plt.close()
            print(f"\nSaved: {out.name} (cell-centered hypothesis)")
        except ImportError:
            print("matplotlib not available")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
