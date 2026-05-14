"""Quick sanity-check plot: midplane slices through the Eulerian pressure field
to confirm the (i,j,k) ordering before opening ParaView.

Cu flyer impacts the specimen — high compressive pressure should appear near the
impact face. Specimen sits at Z in [0, 1] mm, flyer above at Z in [1, ~1.4] mm.

Mesh (cells): 260 (X) x 260 (Y) x 30 (Z)
Origin (cells): about (-6.475, -6.475, -0.075)  i.e. node origin + half-spacing.
"""
import sys
import zlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

NI, NJ, NK = 260, 260, 30
ORIGIN = (-6.5, -6.5, -0.1)
SPACING = 0.05
SENT = 1e9


def decompress_pressure(adf_path: Path) -> np.ndarray:
    data = adf_path.read_bytes()
    pres_idx = data.find(b"PRESSURE")
    off = data.find(b"\x78\x9c", pres_idx)
    d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:]))
    return np.frombuffer(d, dtype="<f8")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    adf = Path(argv[1])
    flat = decompress_pressure(adf)
    pflip = -np.where(np.abs(flat) > SENT, np.nan, flat)  # solid-mech convention

    # Try the standard Autodyn ordering: i fastest, j middle, k slowest
    # numpy reshape(NK, NJ, NI) with default C-order matches that.
    p3d = pflip.reshape(NK, NJ, NI)  # axes (k, j, i)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    vmax = max(abs(np.nanmin(pflip)), abs(np.nanmax(pflip)))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    # Midplane slices
    sl_xy = p3d[NK // 2, :, :]              # constant K (Z)
    sl_xz = p3d[:, NJ // 2, :]              # constant J (Y)
    sl_yz = p3d[:, :, NI // 2]              # constant I (X)

    extent_xy = (ORIGIN[0], ORIGIN[0] + NI * SPACING, ORIGIN[1], ORIGIN[1] + NJ * SPACING)
    extent_xz = (ORIGIN[0], ORIGIN[0] + NI * SPACING, ORIGIN[2], ORIGIN[2] + NK * SPACING)
    extent_yz = (ORIGIN[1], ORIGIN[1] + NJ * SPACING, ORIGIN[2], ORIGIN[2] + NK * SPACING)

    for ax, sl, title, extent, xlabel, ylabel in [
        (axs[0], sl_xy, f"XY plane (k={NK//2}, z={ORIGIN[2]+(NK//2)*SPACING:.2f}mm)", extent_xy, "X (mm)", "Y (mm)"),
        (axs[1], sl_xz, f"XZ plane (j={NJ//2}, y={ORIGIN[1]+(NJ//2)*SPACING:.2f}mm)", extent_xz, "X (mm)", "Z (mm)"),
        (axs[2], sl_yz, f"YZ plane (i={NI//2}, x={ORIGIN[0]+(NI//2)*SPACING:.2f}mm)", extent_yz, "Y (mm)", "Z (mm)"),
    ]:
        im = ax.imshow(sl, origin="lower", extent=extent, cmap="seismic",
                       vmin=-vmax, vmax=vmax, aspect="equal", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        plt.colorbar(im, ax=ax, label="Pressure (GPa, solid-mech)")

    fig.suptitle(f"{adf.stem}  (P range [{np.nanmin(pflip):.3f}, {np.nanmax(pflip):.3f}] GPa)")
    plt.tight_layout()
    out = adf.with_suffix(".pressure_slices.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
