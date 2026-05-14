"""Decode .ad restart -> ParaView VTI on a structured Eulerian grid.

Strategy:
  1. Decode Eulerian AME chunks (X, Y, Z coords for active trackers + variables).
  2. SNAP each tracker to its containing cell on a regular 0.05 mm grid.
     Multiple trackers in the same cell are averaged.
  3. Output as VTI (ImageData) on a fixed 240x240x24 grid covering the user's
     12x12x1.2 mm Eulerian region centered at origin.
  4. NaN for empty cells + uint8 Active mask (1 = filled, 0 = empty).
     Use ParaView's Threshold filter on Active=1 to hide empty cells while
     keeping the structured grid for proper volume/surface rendering.

Time series:
  Each .ad cycle becomes one .vti.  A .pvd file groups them by cycle index.
  Open the .pvd in ParaView to get a time-animated dataset.

Coordinate frame:
  The .ad file uses LOCAL coordinates (Z extent observed [-0.98, +0.10]).
  We pass --z-shift to align with the user's global frame; default 0
  preserves what the .ad actually stores.

Usage:
  python export_ad_vti_v3.py 'glob:*.ad' [--flip-pressure] [--z-shift 0.5]
"""
import sys
import struct
import zlib
import glob as glob_mod
import re
from pathlib import Path
import numpy as np


SENTINEL_THRESHOLD = 1e10

# Default Eulerian grid: 12x12x1.2 mm centered at origin, 0.05 mm spacing.
DEFAULT_ORIGIN = (-6.0, -6.0, -0.6)
DEFAULT_SPACING = (0.05, 0.05, 0.05)
DEFAULT_DIMS_CELLS = (240, 240, 24)

# Eulerian variable positions (validated by value range)
VAR_POS = {
    "X_VELOCITY":  3,
    "Y_VELOCITY":  4,
    "Z_VELOCITY":  5,
    "PRESSURE":    11,
    "DENSITY":     14,
    "SOUND_SPEED": 17,
    "MASS_FRAC":   28,
    "MIS_STRESS":  19,
}


def collect_eul_chunks(ad_path: Path) -> list[bytes]:
    data = ad_path.read_bytes()
    pos = 0
    eul: list[bytes] = []
    in_data = False
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos+4])[0]
        if n == 0 or pos + 8 + n > len(data):
            break
        body = data[pos+4:pos+4+n]
        if struct.unpack(">I", data[pos+4+n:pos+8+n])[0] != n:
            break
        if n >= 50_000:
            in_data = True
        if in_data and n >= 50_000 and body[:2] == b"\x78\x9c":
            try:
                d = zlib.decompress(body)
            except zlib.error:
                d = None
            if d is not None and len(d) % 8 == 0 and len(d) // 8 == 100_000:
                eul.append(d)
        pos += 8 + n
    return eul


def decode_to_grid(ad_path: Path, *, origin: tuple, spacing: tuple,
                   dims_cells: tuple, z_shift: float | None, x_shift: float | None,
                   y_shift: float | None, flip_pressure: bool) -> dict:
    chunks = collect_eul_chunks(ad_path)
    if len(chunks) < 4:
        raise ValueError(f"{ad_path.name}: need >=4 chunks, got {len(chunks)}")

    x = np.frombuffer(chunks[0], dtype="<f8")
    y = np.frombuffer(chunks[1], dtype="<f8")
    z = np.frombuffer(chunks[2], dtype="<f8")
    active = (np.abs(x) < SENTINEL_THRESHOLD) & (np.abs(y) < SENTINEL_THRESHOLD) & (np.abs(z) < SENTINEL_THRESHOLD)

    x_raw = x[active]; y_raw = y[active]; z_raw = z[active]

    # Auto-center each axis if shift not specified
    auto_zshift = -(z_raw.min() + z_raw.max()) / 2.0
    auto_xshift = -(x_raw.min() + x_raw.max()) / 2.0
    auto_yshift = -(y_raw.min() + y_raw.max()) / 2.0
    final_xshift = x_shift if x_shift is not None else auto_xshift
    final_yshift = y_shift if y_shift is not None else auto_yshift
    final_zshift = z_shift if z_shift is not None else auto_zshift

    x_a = x_raw + final_xshift
    y_a = y_raw + final_yshift
    z_a = z_raw + final_zshift

    NI, NJ, NK = dims_cells
    n_total = NI * NJ * NK

    # Snap to cell index
    i_idx = np.round((x_a - origin[0]) / spacing[0]).astype(np.int64)
    j_idx = np.round((y_a - origin[1]) / spacing[1]).astype(np.int64)
    k_idx = np.round((z_a - origin[2]) / spacing[2]).astype(np.int64)

    # Filter to in-range
    in_range = (
        (i_idx >= 0) & (i_idx < NI)
        & (j_idx >= 0) & (j_idx < NJ)
        & (k_idx >= 0) & (k_idx < NK)
    )
    n_in = int(in_range.sum())
    n_oob = int((~in_range).sum())
    flat_idx = (k_idx[in_range] * (NJ * NI) + j_idx[in_range] * NI + i_idx[in_range]).astype(np.int64)

    # Active mask
    active_grid = np.zeros(n_total, dtype=np.uint8)
    np.add.at(active_grid, flat_idx, 1)
    n_unique = int((active_grid > 0).sum())
    active_grid = (active_grid > 0).astype(np.uint8)

    # Build each variable: aggregate by mean (use bincount for sum + count)
    fields: dict[str, np.ndarray] = {"Active": active_grid}
    counts = np.bincount(flat_idx, minlength=n_total).astype(np.float32)
    safe_counts = np.where(counts > 0, counts, 1)

    for name, pos_idx in VAR_POS.items():
        if pos_idx >= len(chunks):
            continue
        var_arr = np.frombuffer(chunks[pos_idx], dtype="<f8")[active][in_range]
        sums = np.bincount(flat_idx, weights=var_arr.astype(np.float64), minlength=n_total)
        means = (sums / safe_counts).astype(np.float32)
        # Empty cells -> NaN
        means[counts == 0] = np.nan
        if flip_pressure and name == "PRESSURE":
            means = -means
        fields[name] = means

    return {
        "fields": fields,
        "n_active_trackers": int(active.sum()),
        "n_in_grid": n_in,
        "n_oob": n_oob,
        "n_unique_cells": n_unique,
        "x_a": x_a, "y_a": y_a, "z_a": z_a,
        "applied_shifts": (final_xshift, final_yshift, final_zshift),
    }


def write_vti(out_path: Path, fields: dict, *, origin: tuple, spacing: tuple,
              dims_cells: tuple) -> None:
    NI, NJ, NK = dims_cells
    extent = f"0 {NI} 0 {NJ} 0 {NK}"
    origin_s = " ".join(f"{x}" for x in origin)
    spacing_s = " ".join(f"{s}" for s in spacing)

    # Build payloads
    payloads: list[tuple[str, bytes, str]] = []
    running_off = 0
    decls = []
    for name, arr in fields.items():
        if arr.dtype == np.uint8:
            payload = arr.tobytes()
            vtk_type = "UInt8"
        else:
            # Replace NaN with 0 (Active mask handles invalidity)
            a = np.where(np.isnan(arr), 0.0, arr).astype(np.float32)
            payload = a.tobytes()
            vtk_type = "Float32"
        payloads.append((name, payload, vtk_type))
        decls.append(
            f'        <DataArray type="{vtk_type}" Name="{name}" format="appended" offset="{running_off}"/>'
        )
        running_off += 8 + len(payload)

    scalars = "PRESSURE" if "PRESSURE" in fields else next(iter(fields))

    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n'
        f'  <ImageData WholeExtent="{extent}" Origin="{origin_s}" Spacing="{spacing_s}">\n'
        f'    <Piece Extent="{extent}">\n'
        f'      <CellData Scalars="{scalars}">\n'
        + "\n".join(decls) + "\n"
        '      </CellData>\n'
        '    </Piece>\n'
        '  </ImageData>\n'
        '  <AppendedData encoding="raw">\n_'
    )
    footer = '\n  </AppendedData>\n</VTKFile>\n'

    with open(out_path, "wb") as f:
        f.write(header.encode("ascii"))
        for name, payload, vtype in payloads:
            f.write(np.array([len(payload)], dtype="<u8").tobytes())
            f.write(payload)
        f.write(footer.encode("ascii"))


_CYCLE_RE = re.compile(r"_(\d+)$")


def write_pvd(pvd_path: Path, snapshots: list[tuple[float, Path]]) -> None:
    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
             '  <Collection>']
    for t, snap_path in snapshots:
        rel = snap_path.relative_to(pvd_path.parent).as_posix()
        lines.append(f'    <DataSet timestep="{t:g}" group="" part="0" file="{rel}"/>')
    lines += ['  </Collection>', '</VTKFile>', '']
    pvd_path.write_text("\n".join(lines), encoding="ascii")


def process(ad_path: Path, *, origin: tuple, spacing: tuple, dims_cells: tuple,
            z_shift: float | None, x_shift: float | None, y_shift: float | None,
            flip_pressure: bool) -> Path | None:
    print(f"\n  {ad_path.name}  ({ad_path.stat().st_size:,} B)")
    try:
        result = decode_to_grid(ad_path, origin=origin, spacing=spacing,
                                dims_cells=dims_cells, z_shift=z_shift,
                                x_shift=x_shift, y_shift=y_shift,
                                flip_pressure=flip_pressure)
    except ValueError as e:
        print(f"    SKIP: {e}")
        return None

    sx, sy, sz = result["applied_shifts"]
    print(f"    trackers (active): {result['n_active_trackers']:,}")
    print(f"    snapped to grid:   {result['n_in_grid']:,} (out-of-range: {result['n_oob']:,})")
    print(f"    unique grid cells: {result['n_unique_cells']:,} of {dims_cells[0]*dims_cells[1]*dims_cells[2]:,}")
    print(f"    applied shifts: dX={sx:+.3f}  dY={sy:+.3f}  dZ={sz:+.3f}")
    print(f"    extent (post-shift): "
          f"X[{result['x_a'].min():.2f}, {result['x_a'].max():.2f}]  "
          f"Y[{result['y_a'].min():.2f}, {result['y_a'].max():.2f}]  "
          f"Z[{result['z_a'].min():.2f}, {result['z_a'].max():.2f}]")

    out = ad_path.with_suffix(".vti")
    write_vti(out, result["fields"], origin=origin, spacing=spacing,
              dims_cells=dims_cells)
    print(f"    -> {out.name}")

    for name, arr in result["fields"].items():
        if arr.dtype == np.uint8:
            continue
        valid = arr[result["fields"]["Active"].astype(bool)]
        if valid.size:
            print(f"      {name:<12}  range=[{np.nanmin(valid):.4g}, {np.nanmax(valid):.4g}]")
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1

    flip_pressure = "--flip-pressure" in argv

    z_shift: float | None = None
    x_shift: float | None = None
    y_shift: float | None = None
    if "--z-shift" in argv:
        z_shift = float(argv[argv.index("--z-shift") + 1])
    if "--x-shift" in argv:
        x_shift = float(argv[argv.index("--x-shift") + 1])
    if "--y-shift" in argv:
        y_shift = float(argv[argv.index("--y-shift") + 1])
    no_auto = "--no-auto-center" in argv
    if no_auto:
        if z_shift is None: z_shift = 0.0
        if x_shift is None: x_shift = 0.0
        if y_shift is None: y_shift = 0.0

    args = []
    skip_next = False
    for i, a in enumerate(argv[1:], 1):
        if skip_next:
            skip_next = False
            continue
        if a in ("--z-shift", "--x-shift", "--y-shift"):
            skip_next = True
            continue
        if a.startswith("--"):
            continue
        args.append(a)

    files: list[Path] = []
    for a in args:
        if a.startswith("glob:"):
            files.extend(Path(p) for p in glob_mod.glob(a[5:]))
        else:
            p = Path(a)
            if "*" in str(p) or "?" in str(p):
                files.extend(Path(x) for x in glob_mod.glob(str(p)))
            else:
                files.append(p)

    if not files:
        print("No files matched")
        return 1

    print(f"Processing {len(files)} .ad file(s)")
    print(f"  grid origin {DEFAULT_ORIGIN}, spacing {DEFAULT_SPACING}, dims {DEFAULT_DIMS_CELLS}")
    print(f"  shifts: x={x_shift}, y={y_shift}, z={z_shift}  (None = auto-center)")
    print(f"  flip_pressure={flip_pressure}")

    snapshots: dict[Path, list[tuple[float, Path]]] = {}
    for f in sorted(files):
        try:
            out = process(f, origin=DEFAULT_ORIGIN, spacing=DEFAULT_SPACING,
                          dims_cells=DEFAULT_DIMS_CELLS,
                          z_shift=z_shift, x_shift=x_shift, y_shift=y_shift,
                          flip_pressure=flip_pressure)
        except Exception as e:
            print(f"  {f.name}: ERROR {e}")
            continue
        if out is None:
            continue
        m = _CYCLE_RE.search(f.stem)
        if m:
            snapshots.setdefault(out.parent, []).append((float(int(m.group(1))), out))

    for parent, snaps in snapshots.items():
        snaps.sort(key=lambda kv: kv[0])
        stem_root = _CYCLE_RE.sub("", snaps[0][1].stem)
        pvd_path = parent / f"{stem_root}_ad_grid.pvd"
        write_pvd(pvd_path, snaps)
        print(f"\nWrote PVD: {pvd_path.name}  ({len(snaps)} timesteps; cycles {int(snaps[0][0])}..{int(snaps[-1][0])})")
        print(f"  In ParaView: File -> Open -> {pvd_path.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
