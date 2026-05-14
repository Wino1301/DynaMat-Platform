"""Decode an Autodyn .ad restart file and export ALL variables as a multi-array VTI.

Pipeline (verified by reconstruction test in reconstruct_ad_field.py):
  1. Walk FORTRAN-unformatted records, find data block (records >= 50 KB).
  2. First Eulerian 100,000-entry chunk-triplet is X, Y, Z coordinates of the
     active AME slots (~26% sentinel for inactive slots).
  3. Subsequent Eulerian chunks (positions 3..N) are variables in the order:
        X-VELOCITY, Y-VELOCITY, Z-VELOCITY, NODE-MASS, VOLUME, PRESSURE, ...
     (matches the variable dictionary at the top of the file).
  4. Map each active slot's XYZ to (i, j, k) cell on the (260, 260, 30) grid.
  5. Write a single .vti per cycle with all variables as named CellData arrays.

Mesh:
  Origin (-6.5, -6.5, -0.1) mm, spacing 0.05 mm, dims (261, 261, 31) nodes.
  Cells indexed (i, j, k) where (i, j, k) = round((x-origin)/spacing).

Convention:
  Pressure stored in Autodyn convention (positive = compression).
  Pass --flip-sign to negate pressure for solid-mech convention.

Usage:
  python export_ad_full.py file.ad [--flip-sign]
  python export_ad_full.py 'glob:*.ad' [--flip-sign]
"""
import sys
import struct
import zlib
import glob as glob_mod
import re
from pathlib import Path
import numpy as np


SENTINEL_THRESHOLD = 1e10
ORIGIN = (-6.5, -6.5, -0.1)
SPACING = (0.05, 0.05, 0.05)
NI, NJ, NK = 260, 260, 30  # cells

# Variable name dictionary derived from the .ad header. Position 0/1/2 are
# X/Y/Z coords; the remaining positions match this list in order.
VAR_NAMES = [
    "X-VELOCITY", "Y-VELOCITY", "Z-VELOCITY", "NODE-MASS", "VOLUME",
    "PRESSURE", "DENSITY",
    "P-STRESS-1", "P-STRESS-2", "P-STRESS-3",
    "STRESS-TXX", "STRESS-TYY", "STRESS-TZZ",
    "STRESS-TXY", "STRESS-TYZ", "STRESS-TZX",
    "MIS-STRESS", "YLD-STRESS",
    "VOID-FRAC",
    "STRAIN-1", "STRAIN-2", "STRAIN-12",
    "STRESS-1", "STRESS-2", "STRESS-12",
    "OLDDENSITY", "EDGE-MASS", "STRAIN-E",
    "STRAIN-EXX", "STRAIN-EYY", "STRAIN-EZZ",
    "STRAIN-EXY", "STRAIN-EYZ", "STRAIN-EZX",
]


def collect_eul_chunks(ad_path: Path) -> list[bytes]:
    """Walk records, return decompressed bytes for each Eulerian 100k-entry chunk."""
    data = ad_path.read_bytes()
    pos = 0
    big_eul: list[bytes] = []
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
                big_eul.append(d)
        pos += 8 + n
    return big_eul


def decode_cycle(ad_path: Path) -> dict:
    """Return {var_name: 1-D array (NI*NJ*NK,) of f32, NaN for empty cells}.

    Only the first triplet's worth of variables is decoded — additional
    triplets (if any) for other materials are ignored for now.
    """
    chunks = collect_eul_chunks(ad_path)
    if len(chunks) < 4:
        raise ValueError(f"{ad_path.name}: need >=4 Eulerian chunks, got {len(chunks)}")

    # First three chunks: X, Y, Z coords
    x_raw = np.frombuffer(chunks[0], dtype="<f8")
    y_raw = np.frombuffer(chunks[1], dtype="<f8")
    z_raw = np.frombuffer(chunks[2], dtype="<f8")
    active = (
        (np.abs(x_raw) < SENTINEL_THRESHOLD)
        & (np.abs(y_raw) < SENTINEL_THRESHOLD)
        & (np.abs(z_raw) < SENTINEL_THRESHOLD)
    )
    n_active = int(active.sum())

    x_a = x_raw[active]
    y_a = y_raw[active]
    z_a = z_raw[active]

    # Map each active slot to a flat cell index on the (NI, NJ, NK) grid
    i = np.clip(np.round((x_a - ORIGIN[0]) / SPACING[0]).astype(np.int64), 0, NI - 1)
    j = np.clip(np.round((y_a - ORIGIN[1]) / SPACING[1]).astype(np.int64), 0, NJ - 1)
    k = np.clip(np.round((z_a - ORIGIN[2]) / SPACING[2]).astype(np.int64), 0, NK - 1)
    flat = k * (NJ * NI) + j * NI + i  # C-order (i fast, j middle, k slow)

    n_cells = NI * NJ * NK
    out: dict[str, np.ndarray] = {}

    # Active mask as a CellData array
    mask_arr = np.zeros(n_cells, dtype=np.uint8)
    mask_arr[flat] = 1
    out["Active"] = mask_arr

    # Decode variables in dictionary order from positions 3..(3+N-1)
    n_var_chunks = min(len(chunks) - 3, len(VAR_NAMES))
    for v_idx in range(n_var_chunks):
        var_chunk = np.frombuffer(chunks[3 + v_idx], dtype="<f8")
        var_active = var_chunk[active]
        out_arr = np.full(n_cells, np.nan, dtype=np.float32)
        out_arr[flat] = var_active.astype(np.float32)
        out[VAR_NAMES[v_idx]] = out_arr

    return {
        "n_active": n_active,
        "n_decoded": n_var_chunks,
        "x_a": x_a, "y_a": y_a, "z_a": z_a,
        "fields": out,
    }


def write_multivar_vti(out_path: Path, fields: dict, *, flip_sign: bool = False) -> None:
    """Write a VTI file with all variables as appended-binary CellData arrays."""
    # Optionally flip pressure sign
    field_list: list[tuple[str, np.ndarray, str]] = []
    for name, arr in fields.items():
        if name == "Active":
            field_list.append((name, arr.astype(np.uint8), "UInt8"))
            continue
        a = arr.copy()
        if flip_sign and name == "PRESSURE":
            a = -a
        # Replace NaN with 0 in the actual stored array (paraview can be
        # unhappy with NaN); the Active mask flags valid cells.
        a = np.where(np.isnan(a), 0.0, a).astype(np.float32)
        field_list.append((name, a, "Float32"))

    extent = f"0 {NI} 0 {NJ} 0 {NK}"
    origin = " ".join(f"{x}" for x in ORIGIN)
    spacing = " ".join(f"{s}" for s in SPACING)

    # Build header
    payloads: list[bytes] = []
    offset = 0
    array_decls: list[str] = []
    for name, arr, vtk_type in field_list:
        payload = arr.tobytes()
        payloads.append(payload)
        array_decls.append(
            f'        <DataArray type="{vtk_type}" Name="{name}" format="appended" offset="{offset}"/>'
        )
        offset += 8 + len(payload)

    scalars_attr = field_list[1][0] if len(field_list) > 1 else field_list[0][0]
    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n'
        f'  <ImageData WholeExtent="{extent}" Origin="{origin}" Spacing="{spacing}">\n'
        f'    <Piece Extent="{extent}">\n'
        f'      <CellData Scalars="{scalars_attr}">\n'
        + "\n".join(array_decls) + "\n"
        '      </CellData>\n'
        '    </Piece>\n'
        '  </ImageData>\n'
        '  <AppendedData encoding="raw">\n_'
    )
    footer = '\n  </AppendedData>\n</VTKFile>\n'

    with open(out_path, "wb") as f:
        f.write(header.encode("ascii"))
        for payload in payloads:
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


def process(ad_path: Path, *, flip_sign: bool = False) -> Path | None:
    print(f"\n  {ad_path.name}  ({ad_path.stat().st_size:,} B)")
    result = decode_cycle(ad_path)
    print(f"    active AME cells: {result['n_active']:,} / 100,000")
    print(f"    decoded variables: {result['n_decoded']}")
    print(f"    spatial extent: X[{result['x_a'].min():.2f}, {result['x_a'].max():.2f}]  "
          f"Y[{result['y_a'].min():.2f}, {result['y_a'].max():.2f}]  "
          f"Z[{result['z_a'].min():.2f}, {result['z_a'].max():.2f}] mm")

    out = ad_path.with_suffix(".vti")
    write_multivar_vti(out, result["fields"], flip_sign=flip_sign)
    print(f"    -> {out.name}")

    # Show variable summaries
    for name, arr in result["fields"].items():
        if name == "Active":
            continue
        valid = arr[result["fields"]["Active"].astype(bool)]
        if valid.size:
            print(f"      {name:<14}  range=[{np.nanmin(valid):.4g}, {np.nanmax(valid):.4g}]  mean={np.nanmean(valid):.4g}")

    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1

    flip_sign = "--flip-sign" in argv
    args = [a for a in argv[1:] if not a.startswith("--")]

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

    print(f"Processing {len(files)} .ad file(s)  flip_sign={flip_sign}")
    snapshots: dict[Path, list[tuple[float, Path]]] = {}
    for f in sorted(files):
        try:
            out = process(f, flip_sign=flip_sign)
        except Exception as e:
            print(f"  {f.name}: ERROR {e}")
            continue
        if out is None:
            continue
        m = _CYCLE_RE.search(f.stem)
        if m:
            cycle = int(m.group(1))
            t_ms = cycle  # use cycle index as time placeholder
            snapshots.setdefault(out.parent, []).append((float(t_ms), out))

    for parent, snaps in snapshots.items():
        snaps.sort(key=lambda kv: kv[0])
        stem_root = _CYCLE_RE.sub("", snaps[0][1].stem)
        pvd_path = parent / f"{stem_root}_ad_fields.pvd"
        write_pvd(pvd_path, snaps)
        print(f"\nWrote PVD: {pvd_path}  ({len(snaps)} snapshots, time = cycle index)")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
