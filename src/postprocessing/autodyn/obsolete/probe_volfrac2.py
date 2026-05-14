"""Test buffer layout hypothesis: VolFrac stored as (32, 262, 262) C-order,
real cells at [0:30, 0:260, 0:260] = 2,028,000.
"""
import sys
import zlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


SENTINEL = 1e9


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def main(slb_path):
    p = Path(slb_path)
    print(f"=== {p.name} ===\n")
    data = p.read_bytes()

    # Decode just chunks 15-18 (VolFracs)
    chunks = []
    for off in find_zlib(data):
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= 1_000_000:
            chunks.append((off, d))
    chunks.sort()

    volfracs = []
    for i, (off, d) in enumerate(chunks):
        n = len(d) // 8
        arr = np.frombuffer(d[:n*8], dtype="<f8")
        if 0 <= arr.min() and arr.max() <= 1.001 and len(arr) == 2_196_608 and 0.001 < arr.mean() < 0.5:
            volfracs.append((i, arr))
    print(f"VolFrac chunks: {[i for i, _ in volfracs]}")

    # Test layout hypothesis: (32, 262, 262) C-order
    # Try slicing [0:30, 0:260, 0:260] for cells
    sums_3d = np.zeros((30, 260, 260), dtype=np.float64)
    for i, arr in volfracs:
        a3d = arr.reshape(32, 262, 262)
        a_cells = a3d[0:30, 0:260, 0:260]
        sums_3d += a_cells
    print(f"\nCell-grid extraction: shape {sums_3d.shape}")
    print(f"  total fraction: min={sums_3d.min():.4g}, max={sums_3d.max():.4g}, mean={sums_3d.mean():.4g}")
    print(f"  cells with sum > 0.99: {(sums_3d > 0.99).sum():,}")
    print(f"  cells with sum > 0.001: {(sums_3d > 0.001).sum():,}")

    # Visualize 3 z-slices through the lattice
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, k in [(axs[0], 5), (axs[1], 15), (axs[2], 25)]:
        im = ax.imshow(sums_3d[k], origin="lower", cmap="viridis", vmin=0, vmax=1,
                       extent=(-6.5, 6.5, -6.5, 6.5))
        ax.set_title(f"Sum-of-VF, k={k} (z={-0.1+0.05*k:.2f}mm)")
        ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)")
        plt.colorbar(im, ax=ax)
    plt.tight_layout()
    out = p.parent / "volfrac_layout_test.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {out.name}")

    # Also visualize per-material to see lattice constituents
    if len(volfracs) >= 4:
        fig, axs = plt.subplots(1, len(volfracs), figsize=(4.5 * len(volfracs), 4.6))
        z_mid = 15
        for ax, (i, arr) in zip(axs.flat, volfracs):
            a_cells = arr.reshape(32, 262, 262)[0:30, 0:260, 0:260]
            im = ax.imshow(a_cells[z_mid], origin="lower", cmap="viridis", vmin=0, vmax=1,
                           extent=(-6.5, 6.5, -6.5, 6.5))
            ax.set_title(f"Material chunk #{i}, z=mid")
            plt.colorbar(im, ax=ax)
        plt.tight_layout()
        out2 = p.parent / "volfrac_per_material.png"
        plt.savefig(out2, dpi=110, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out2.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
