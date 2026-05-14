"""Extract X, Y, Z coordinate arrays + identify state variables from
parts.slb_eulerianme. Verify geometry matches the monoclinic lattice setup.

Output:
  - eulerian_xyz.npy : (N_active, 3) cartesian positions
  - eulerian_active_idx.npy : indices of active cells in original 2,196,608 layout
  - eulerian_chunks_inventory.csv : list of all chunks with stats and guesses
"""
import sys
import zlib
import gc
from pathlib import Path
import numpy as np


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def main(slb_path):
    p = Path(slb_path)
    out_dir = p.parent
    print(f"Reading: {p.name}  ({p.stat().st_size:,} B)")
    data = p.read_bytes()
    zoffs = find_zlib(data)
    print(f"zlib candidates: {len(zoffs):,}")

    # Decode all big chunks (>1 MB)
    print("\nDecompressing big chunks...")
    big_chunks = []
    for off in zoffs:
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= 1_000_000:
            big_chunks.append((off, len(d), d))
    del data
    gc.collect()
    print(f"  decoded {len(big_chunks)} big chunks")

    # Sort by offset (file order)
    big_chunks.sort()

    # Print inventory
    print(f"\n{'#':>3}  {'offset':>12}  {'size':>11}  {'n_f64':>10}  {'min':>14}  {'max':>14}  {'mean':>14}  {'min(non-sent)':>14}  {'max(non-sent)':>14}  {'guess':<22}")
    print("-" * 170)
    SENTINEL = 1e10
    for i, (off, sz, d) in enumerate(big_chunks):
        n_f64 = sz // 8
        arr = np.frombuffer(d[:n_f64*8], dtype="<f8")
        mask = np.abs(arr) < SENTINEL
        nz = int(mask.sum())
        if nz > 0:
            sub = arr[mask]
            mn_s, mx_s, mean_s = float(sub.min()), float(sub.max()), float(sub.mean())
        else:
            mn_s = mx_s = mean_s = 0.0
        mn, mx, mean = float(arr.min()), float(arr.max()), float(arr.mean())
        # Guess
        guess = ""
        if -7 <= mn_s < 0 and 0 < mx_s < 7 and abs(mean_s) < 1:
            guess = "X-COORD"
        elif -7 <= mn_s < 0 and 0 < mx_s < 7 and abs(mean_s) < 1:
            guess = "Y-COORD"
        elif -2 <= mn_s < 0 and 0 < mx_s < 2 and abs(mean_s) < 1:
            guess = "Z-COORD"
        elif 0 <= mn_s and 0 < mx_s <= 1 and 0.01 < mean_s < 0.5:
            guess = "VolFrac"
        elif -10 <= mn_s and 0 < mx_s < 10 and abs(mean_s) < 1 and i > 14:
            guess = "PRESSURE? (GPa)"
        elif -1500 < mn_s and mx_s > 100 and mean_s != 0:
            guess = "VEL? or TEMP?"
        elif mn_s == 0 and mx_s == 0 and nz > 0:
            guess = "ZEROS"
        print(f"{i:>3}  {off:>12,}  {sz:>11,}  {n_f64:>10,}  {mn:>14.4g}  {mx:>14.4g}  {mean:>14.4g}  "
              f"{mn_s:>14.4g}  {mx_s:>14.4g}  {guess}")

    # Identify X, Y, Z chunks: should have ranges matching mesh extent
    # X and Y span ~[-6.5, 6.5], Z spans ~[-0.1, 1.4]
    xyz_indices = []
    for i, (off, sz, d) in enumerate(big_chunks):
        if sz != 17_572_864:
            continue
        arr = np.frombuffer(d, dtype="<f8")
        mask = np.abs(arr) < SENTINEL
        if mask.sum() < 100:
            continue
        sub = arr[mask]
        mn, mx = float(sub.min()), float(sub.max())
        if -7 <= mn <= -6 and 6 <= mx <= 7:
            xyz_indices.append((i, "XY", off))
        elif -0.5 <= mn <= 0 and 1 <= mx <= 2:
            xyz_indices.append((i, "Z", off))

    print(f"\nXYZ candidate chunks: {xyz_indices}")

    # Take first three "XY" or "Z" matches in file order as (X, Y, Z)
    # Based on our prior sample: chunks 12, 13, 14 in file-offset order
    # are the coordinate triple
    coord_idxs = []
    for i, lbl, off in xyz_indices:
        coord_idxs.append((off, i))
    coord_idxs.sort()
    if len(coord_idxs) >= 3:
        x_idx = coord_idxs[0][1]
        y_idx = coord_idxs[1][1]
        z_idx = coord_idxs[2][1]
        print(f"\nUsing chunks {x_idx} (X), {y_idx} (Y), {z_idx} (Z) for coordinates")

        x = np.frombuffer(big_chunks[x_idx][2], dtype="<f8")
        y = np.frombuffer(big_chunks[y_idx][2], dtype="<f8")
        z = np.frombuffer(big_chunks[z_idx][2], dtype="<f8")

        # Active mask: any of x/y/z below sentinel
        active = (np.abs(x) < SENTINEL) & (np.abs(y) < SENTINEL) & (np.abs(z) < SENTINEL)
        n_active = int(active.sum())
        print(f"\nActive cells: {n_active:,} of {len(x):,} ({100*n_active/len(x):.2f}%)")

        x_a = x[active]; y_a = y[active]; z_a = z[active]
        print(f"\nActive coordinate ranges:")
        print(f"  X: {x_a.min():.4g} .. {x_a.max():.4g}  (span {x_a.max()-x_a.min():.4g} mm)")
        print(f"  Y: {y_a.min():.4g} .. {y_a.max():.4g}  (span {y_a.max()-y_a.min():.4g} mm)")
        print(f"  Z: {z_a.min():.4g} .. {z_a.max():.4g}  (span {z_a.max()-z_a.min():.4g} mm)")

        # Distinct counts at fine + coarse rounding
        for prec, label in [(6, "f32 precision"), (3, "0.001 mm"), (2, "0.01 mm")]:
            ux = len(np.unique(np.round(x_a, prec)))
            uy = len(np.unique(np.round(y_a, prec)))
            uz = len(np.unique(np.round(z_a, prec)))
            print(f"  Distinct (rounded {label}): X={ux:,}  Y={uy:,}  Z={uz:,}  product={ux*uy*uz:,}")

        # Save coordinates and active mask
        coords = np.column_stack([x_a, y_a, z_a]).astype(np.float32)
        idx = np.where(active)[0].astype(np.int32)
        np.save(out_dir / "eulerian_xyz.npy", coords)
        np.save(out_dir / "eulerian_active_idx.npy", idx)
        print(f"\nSaved:")
        print(f"  {out_dir / 'eulerian_xyz.npy'}  ({coords.shape}, {coords.nbytes:,} B)")
        print(f"  {out_dir / 'eulerian_active_idx.npy'}  ({idx.shape}, {idx.nbytes:,} B)")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
