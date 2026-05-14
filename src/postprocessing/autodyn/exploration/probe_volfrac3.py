"""Verify (262, 262, 32) C-order layout: axis 0 = I (X), axis 1 = J (Y), axis 2 = K (Z).
Real cells: [0:260, 0:260, 0:30].

Plot midplane lattice slices with correct layout.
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


def main(slb_path):
    p = Path(slb_path)
    data = p.read_bytes()
    chunks = []
    for off in find_zlib(data):
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= 1_000_000:
            chunks.append((off, d))
    chunks.sort()

    # Chunks 15-18 = VolFracs
    volfracs = []
    for i, (off, d) in enumerate(chunks):
        if 15 <= i <= 18:
            arr = np.frombuffer(d, dtype="<f8")
            volfracs.append(arr)

    # Layout: (262, 262, 32) C-order. Cells at [0:260, 0:260, 0:30].
    cell_slices = []
    for arr in volfracs:
        a3d = arr.reshape(262, 262, 32)
        # Take cells [0:260, 0:260, 0:30] -> shape (260, 260, 30)
        cells = a3d[0:260, 0:260, 0:30]
        cell_slices.append(cells)
    stacked = np.stack(cell_slices)  # shape (4, 260, 260, 30)
    print(f"Stacked: {stacked.shape}")

    sums = stacked.sum(axis=0)
    print(f"Sum: min={sums.min()}, max={sums.max()}, mean={sums.mean():.4g}")
    print(f"  cells with sum > 0.99: {(sums > 0.99).sum():,}")
    print(f"  cells with sum > 0.001: {(sums > 0.001).sum():,}")

    # Visualize z-slices (Z is last axis now)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, k, label in [
        (axs[0], 5, f"k=5 (z={-0.1+0.05*5+0.025:.2f}mm, near low face)"),
        (axs[1], 15, f"k=15 (z={-0.1+0.05*15+0.025:.2f}mm, mid)"),
        (axs[2], 25, f"k=25 (z={-0.1+0.05*25+0.025:.2f}mm, near high face)"),
    ]:
        sl = sums[:, :, k].T  # transpose so X is horizontal, Y is vertical
        im = ax.imshow(sl, origin="lower", cmap="viridis", vmin=0, vmax=1,
                       extent=(-6.5, 6.5, -6.5, 6.5))
        ax.set_title(f"Sum-of-VF, {label}")
        ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
        plt.colorbar(im, ax=ax)
    plt.tight_layout()
    out = p.parent / "volfrac_correct_layout.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out.name}")

    # Per-material visualization at z=mid
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.6))
    for ax, mat in zip(axs, range(4)):
        sl = stacked[mat, :, :, 15].T
        im = ax.imshow(sl, origin="lower", cmap="viridis", vmin=0, vmax=1,
                       extent=(-6.5, 6.5, -6.5, 6.5))
        ax.set_title(f"Material chunk #{15+mat}, z=mid")
        ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
        plt.colorbar(im, ax=ax)
    plt.tight_layout()
    out2 = p.parent / "volfrac_per_material_correct.png"
    plt.savefig(out2, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out2.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
