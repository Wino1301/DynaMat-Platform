"""Reconstruct an Eulerian field from .ad AME chunks.

Hypothesis: pos 0/1/2 of big_eul chunks are X, Y, Z coordinates per AME slot.
Sentinel-filtered: ~74k active slots out of 100k. Pair these with a
variable chunk (e.g. PRESSURE at pos 11 with peak +13 GPa) to scatter-plot
the field in space.

If the scatter plot shows a coherent specimen geometry, the AME → spatial
mapping is just (active_slot[i] -> XYZ[i]).
"""
import sys
import struct
import zlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


SENTINEL_THRESHOLD = 1e10


def main(path_ad):
    p = Path(path_ad)
    print(f"=== {p.name} ===\n")
    data = p.read_bytes()

    pos = 0; idx = 0
    big_eul = []  # (idx, decompressed bytes)
    in_data = False
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos+4])[0]
        if n == 0 or pos + 8 + n > len(data): break
        body = data[pos+4:pos+4+n]
        if struct.unpack(">I", data[pos+4+n:pos+8+n])[0] != n: break
        if n >= 50_000:
            in_data = True
        if in_data and n >= 50_000 and body[:2] == b"\x78\x9c":
            try:
                d = zlib.decompress(body)
            except zlib.error:
                d = None
            if d is not None and len(d) % 8 == 0 and len(d) // 8 == 100_000:
                big_eul.append((idx, d))
        pos += 8 + n; idx += 1

    print(f"Eulerian 100k chunks: {len(big_eul)}\n")

    # Pos 0, 1, 2 should be X, Y, Z coords
    x_chunk = np.frombuffer(big_eul[0][1], dtype="<f8")
    y_chunk = np.frombuffer(big_eul[1][1], dtype="<f8")
    z_chunk = np.frombuffer(big_eul[2][1], dtype="<f8")

    print(f"X chunk (rec {big_eul[0][0]}): range [{x_chunk[np.abs(x_chunk)<SENTINEL_THRESHOLD].min():.4g}, {x_chunk[np.abs(x_chunk)<SENTINEL_THRESHOLD].max():.4g}]")
    print(f"Y chunk (rec {big_eul[1][0]}): range [{y_chunk[np.abs(y_chunk)<SENTINEL_THRESHOLD].min():.4g}, {y_chunk[np.abs(y_chunk)<SENTINEL_THRESHOLD].max():.4g}]")
    print(f"Z chunk (rec {big_eul[2][0]}): range [{z_chunk[np.abs(z_chunk)<SENTINEL_THRESHOLD].min():.4g}, {z_chunk[np.abs(z_chunk)<SENTINEL_THRESHOLD].max():.4g}]")

    active_mask = (np.abs(x_chunk) < SENTINEL_THRESHOLD) & (np.abs(y_chunk) < SENTINEL_THRESHOLD) & (np.abs(z_chunk) < SENTINEL_THRESHOLD)
    n_active = active_mask.sum()
    print(f"\nActive AME slots (XYZ all finite): {n_active:,} of 100,000")

    # Pull active coordinates
    x_a = x_chunk[active_mask]
    y_a = y_chunk[active_mask]
    z_a = z_chunk[active_mask]
    print(f"Active X: [{x_a.min():.3f}, {x_a.max():.3f}]  Y: [{y_a.min():.3f}, {y_a.max():.3f}]  Z: [{z_a.min():.3f}, {z_a.max():.3f}]")

    # PRESSURE candidate: pos 11 (peak +13 GPa) — first big positive pressure chunk
    p_chunk = np.frombuffer(big_eul[11][1], dtype="<f8")
    p_active = p_chunk[active_mask]
    print(f"\nPRESSURE chunk (pos 11, rec {big_eul[11][0]}):")
    print(f"  full range: [{p_chunk.min():.4g}, {p_chunk.max():.4g}]")
    print(f"  at active slots: [{p_active.min():.4g}, {p_active.max():.4g}]")

    # Inactive-slot values (where coords are sentinel)
    p_inactive = p_chunk[~active_mask]
    print(f"  at INACTIVE slots: [{p_inactive.min():.4g}, {p_inactive.max():.4g}]  (should be ~0)")

    # Plot the active points colored by pressure
    fig = plt.figure(figsize=(15, 5))

    # XY view (top down)
    ax1 = fig.add_subplot(131)
    sc = ax1.scatter(x_a, y_a, c=p_active, s=2, cmap="seismic",
                     vmin=-15, vmax=15, alpha=0.6)
    ax1.set_aspect("equal")
    ax1.set_xlabel("X (mm)"); ax1.set_ylabel("Y (mm)")
    ax1.set_title("XY scatter (top view)")
    plt.colorbar(sc, ax=ax1, label="Pressure (GPa)")

    # XZ view (side)
    ax2 = fig.add_subplot(132)
    sc = ax2.scatter(x_a, z_a, c=p_active, s=2, cmap="seismic",
                     vmin=-15, vmax=15, alpha=0.6)
    ax2.set_aspect("equal")
    ax2.set_xlabel("X (mm)"); ax2.set_ylabel("Z (mm)")
    ax2.set_title("XZ scatter (side view)")
    plt.colorbar(sc, ax=ax2, label="Pressure (GPa)")

    # YZ view
    ax3 = fig.add_subplot(133)
    sc = ax3.scatter(y_a, z_a, c=p_active, s=2, cmap="seismic",
                     vmin=-15, vmax=15, alpha=0.6)
    ax3.set_aspect("equal")
    ax3.set_xlabel("Y (mm)"); ax3.set_ylabel("Z (mm)")
    ax3.set_title("YZ scatter (side view)")
    plt.colorbar(sc, ax=ax3, label="Pressure (GPa)")

    plt.suptitle(f"AME PRESSURE reconstruction — {p.stem}, {n_active:,} active cells")
    plt.tight_layout()
    out = p.parent / f"{p.stem}.ame_test.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {out.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
