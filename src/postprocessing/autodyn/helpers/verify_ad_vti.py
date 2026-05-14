"""Visual sanity check of the multi-variable VTI exported from .ad.

Plot midplane slices for the most important fields:
  - The 'Active' mask: should show specimen-shaped pattern
  - Pos-11 (positive pressure-class): should be near impact face
  - Pos-14 (density-class): should match Cu/Al/SS distributions
  - Pos-17 (wave-speed-class): non-zero in solid material
"""
import sys
import struct
import zlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from export_ad_full import collect_eul_chunks, ORIGIN, SPACING, NI, NJ, NK, SENTINEL_THRESHOLD


def main(path):
    p = Path(path)
    print(f"=== {p.name} ===\n")
    chunks = collect_eul_chunks(p)
    print(f"Eulerian chunks: {len(chunks)}\n")

    x = np.frombuffer(chunks[0], dtype="<f8")
    y = np.frombuffer(chunks[1], dtype="<f8")
    z = np.frombuffer(chunks[2], dtype="<f8")
    active = (np.abs(x) < SENTINEL_THRESHOLD) & (np.abs(y) < SENTINEL_THRESHOLD) & (np.abs(z) < SENTINEL_THRESHOLD)

    x_a = x[active]; y_a = y[active]; z_a = z[active]

    # Compute (i, j, k) for each active slot
    i = np.clip(np.round((x_a - ORIGIN[0]) / SPACING[0]).astype(np.int64), 0, NI - 1)
    j = np.clip(np.round((y_a - ORIGIN[1]) / SPACING[1]).astype(np.int64), 0, NJ - 1)
    k = np.clip(np.round((z_a - ORIGIN[2]) / SPACING[2]).astype(np.int64), 0, NK - 1)

    n_cells = NI * NJ * NK

    # Pick a few interesting positions
    candidates = [(3, "Pos-3 (X-VEL?)"),
                  (5, "Pos-5 (Z-VEL?)"),
                  (11, "Pos-11 (Pressure+)"),
                  (14, "Pos-14 (Density?)"),
                  (17, "Pos-17 (WaveSpd?)"),
                  (21, "Pos-21 (Pressure-)")]

    fig, axs = plt.subplots(2, 3, figsize=(18, 9))
    for ax, (pos, label) in zip(axs.flat, candidates):
        if pos >= len(chunks):
            ax.set_visible(False)
            continue
        var = np.frombuffer(chunks[pos], dtype="<f8")
        var_a = var[active]
        # Build 3D grid
        grid = np.full((NK, NJ, NI), np.nan, dtype=np.float32)
        flat_idx = k * (NJ * NI) + j * NI + i
        grid.flat[flat_idx] = var_a.astype(np.float32)
        # Z midplane (k=15)
        sl = grid[15]
        finite = np.isfinite(sl)
        if finite.any():
            vmin = float(np.nanmin(sl))
            vmax = float(np.nanmax(sl))
            if vmin == vmax:
                vmin, vmax = vmin - 1, vmax + 1
        else:
            vmin, vmax = -1, 1
        im = ax.imshow(sl, origin="lower", cmap="seismic" if vmin < 0 < vmax else "viridis",
                       extent=(-6.5, 6.5, -6.5, 6.5),
                       vmin=vmin, vmax=vmax)
        ax.set_title(f"{label}\nrange=[{vmin:.4g}, {vmax:.4g}]")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    out = p.parent / f"{p.stem}.ad_verify.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
