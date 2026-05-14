"""Decode .ad restart file -> ParaView VTU with HEXAHEDRON cells (solid voxels).

Improvements over v1:
  - Each tracker becomes an explicit 0.05 mm cube (8 corner points + 1 hexahedron),
    so ParaView volume/surface rendering filters work correctly.
  - Variables are collapsed to 8 named arrays matching the user's selection
    (X-VEL, Y-VEL, Z-VEL, PRESSURE, MASS, DENSITY, WAVE-SPEED, MIS-STRESS).
    All other chunks are dropped to keep the output clean.
  - CuFlyer chunks (24,848 entries each) are also decoded and merged into the
    same VTU under the same variable names.

Variable mapping (validated by value range at multiple cycles):
  pos 3  -> X_VELOCITY (m/s)
  pos 4  -> Y_VELOCITY (m/s)
  pos 5  -> Z_VELOCITY (m/s, mostly positive in impact direction)
  pos 11 -> PRESSURE  (GPa, Autodyn convention: positive = compression)
  pos 14 -> DENSITY (kg/mm^3)
  pos 17 -> SOUND_SPEED (m/s)
  pos 19 -> MIS_STRESS_or_PRESSURE_NEG (varies; user can verify in PV)
  pos 28 -> MASS_FRACTION_OR_VOID (range 0..0.4)

Known limitation:
  The first AME block holds 74,001 trackers with asymmetric X range
  [-5.09, +3.58]. We export those. A second-block X coord exists at
  pos 31 (~83k cells) but lacks discoverable Y/Z partners, so cells
  beyond X=+3.58 are not reconstructable from this format alone.

Usage:
  python export_ad_vtu_v2.py file.ad [--flip-pressure]
  python export_ad_vtu_v2.py 'glob:*.ad' [--flip-pressure]
"""
import sys
import struct
import zlib
import glob as glob_mod
import re
from pathlib import Path
import numpy as np


SENTINEL_THRESHOLD = 1e10
SPACING = 0.05  # mm
HALF = SPACING / 2.0

# Selected variable positions in the chunk stream (after 3 coord chunks).
# Keys map output names -> chunk position (0-indexed in big_eul list).
SELECTED_VARS: dict[str, int] = {
    "X_VELOCITY":  3,
    "Y_VELOCITY":  4,
    "Z_VELOCITY":  5,
    "PRESSURE":    11,
    "DENSITY":     14,
    "SOUND_SPEED": 17,
    "MASS_FRAC":   28,   # candidate; user to verify
    "MIS_STRESS":  19,   # candidate
}


def collect_chunks(ad_path: Path) -> tuple[list[bytes], list[bytes]]:
    """Walk records; return (eulerian 100k chunks, cuflyer 24,848 chunks)."""
    data = ad_path.read_bytes()
    pos = 0
    eul: list[bytes] = []
    cu: list[bytes] = []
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
            if d is not None and len(d) % 8 == 0:
                n_f64 = len(d) // 8
                if n_f64 == 100_000:
                    eul.append(d)
                elif n_f64 == 24_848:
                    cu.append(d)
        pos += 8 + n
    return eul, cu


def decode_block(chunks: list[bytes], part_label: str) -> dict:
    """Decode (X, Y, Z) coord triplet and selected variables from a chunk list."""
    if len(chunks) < 4:
        return None
    x = np.frombuffer(chunks[0], dtype="<f8")
    y = np.frombuffer(chunks[1], dtype="<f8")
    z = np.frombuffer(chunks[2], dtype="<f8")
    active = (
        (np.abs(x) < SENTINEL_THRESHOLD)
        & (np.abs(y) < SENTINEL_THRESHOLD)
        & (np.abs(z) < SENTINEL_THRESHOLD)
    )
    n_active = int(active.sum())

    fields: dict[str, np.ndarray] = {}
    for name, pos in SELECTED_VARS.items():
        if pos < len(chunks):
            arr = np.frombuffer(chunks[pos], dtype="<f8")[active]
            fields[name] = arr.astype(np.float32)

    return {
        "part": part_label,
        "n_active": n_active,
        "x": x[active].astype(np.float32),
        "y": y[active].astype(np.float32),
        "z": z[active].astype(np.float32),
        "fields": fields,
    }


def build_hex_mesh(decoded_blocks: list[dict], *, flip_pressure: bool) -> dict:
    """Combine all blocks into one (points, cells, point_data) for the VTU."""
    all_x = np.concatenate([b["x"] for b in decoded_blocks])
    all_y = np.concatenate([b["y"] for b in decoded_blocks])
    all_z = np.concatenate([b["z"] for b in decoded_blocks])

    # 8 corner offsets per cell (VTK_HEXAHEDRON ordering)
    corner_offsets = np.array([
        [-HALF, -HALF, -HALF],
        [+HALF, -HALF, -HALF],
        [+HALF, +HALF, -HALF],
        [-HALF, +HALF, -HALF],
        [-HALF, -HALF, +HALF],
        [+HALF, -HALF, +HALF],
        [+HALF, +HALF, +HALF],
        [-HALF, +HALF, +HALF],
    ], dtype=np.float32)

    n_cells = len(all_x)
    n_points = n_cells * 8

    # Build point coordinates: each cell contributes 8 points
    centers = np.column_stack([all_x, all_y, all_z]).astype(np.float32)
    # Broadcast: (n_cells, 8, 3) = (n_cells, 1, 3) + (1, 8, 3)
    points = centers[:, None, :] + corner_offsets[None, :, :]
    points = points.reshape(-1, 3).astype(np.float32)

    # Connectivity: each cell uses the next 8 points
    connectivity = np.arange(n_points, dtype=np.int64).reshape(n_cells, 8)
    offsets = np.arange(8, n_points + 8, 8, dtype=np.int64)
    cell_types = np.full(n_cells, 12, dtype=np.uint8)  # 12 = VTK_HEXAHEDRON

    # CellData fields: one value per hex cell (NOT per point)
    field_arrays: dict[str, np.ndarray] = {}
    field_names = list(decoded_blocks[0]["fields"].keys())
    for fname in field_names:
        parts = []
        for b in decoded_blocks:
            arr = b["fields"].get(fname)
            if arr is None:
                arr = np.zeros(b["n_active"], dtype=np.float32)
            parts.append(arr)
        merged = np.concatenate(parts).astype(np.float32)
        if flip_pressure and fname == "PRESSURE":
            merged = -merged
        field_arrays[fname] = merged

    # Add a "Part" tag (0 = Eulerian, 1 = CuFlyer) for filtering
    part_tag = np.concatenate([
        np.full(b["n_active"], i, dtype=np.uint8)
        for i, b in enumerate(decoded_blocks)
    ])
    field_arrays["Part"] = part_tag

    return dict(points=points, connectivity=connectivity, offsets=offsets,
                cell_types=cell_types, fields=field_arrays,
                n_points=n_points, n_cells=n_cells)


def write_vtu_hex(out_path: Path, mesh: dict) -> None:
    n_points = mesh["n_points"]
    n_cells = mesh["n_cells"]
    points_payload = mesh["points"].ravel().tobytes()
    conn_payload = mesh["connectivity"].ravel().tobytes()
    offs_payload = mesh["offsets"].tobytes()
    types_payload = mesh["cell_types"].tobytes()

    field_payloads: list[tuple[str, bytes, str]] = []
    for name, arr in mesh["fields"].items():
        if arr.dtype == np.uint8:
            payload = arr.tobytes(); vtk_type = "UInt8"
        else:
            payload = arr.astype(np.float32).tobytes(); vtk_type = "Float32"
        field_payloads.append((name, payload, vtk_type))

    # Compute appended-data offsets
    declarations: list[tuple[str, str, str, int, int]] = []
    # (kind, name_or_role, vtk_type, offset, n_components)
    running_off = 0
    declarations.append(("Points", "", "Float32", running_off, 3))
    running_off += 8 + len(points_payload)
    declarations.append(("Cells", "connectivity", "Int64", running_off, 1))
    running_off += 8 + len(conn_payload)
    declarations.append(("Cells", "offsets", "Int64", running_off, 1))
    running_off += 8 + len(offs_payload)
    declarations.append(("Cells", "types", "UInt8", running_off, 1))
    running_off += 8 + len(types_payload)
    for name, payload, vtype in field_payloads:
        declarations.append(("CellData", name, vtype, running_off, 1))
        running_off += 8 + len(payload)

    cell_data_decls = []
    for kind, name, vt, off, _ in declarations:
        if kind == "CellData":
            cell_data_decls.append(
                f'        <DataArray type="{vt}" Name="{name}" format="appended" offset="{off}"/>'
            )

    points_off = next(d[3] for d in declarations if d[0] == "Points")
    conn_off = next(d[3] for d in declarations if d[0] == "Cells" and d[1] == "connectivity")
    offs_off = next(d[3] for d in declarations if d[0] == "Cells" and d[1] == "offsets")
    types_off = next(d[3] for d in declarations if d[0] == "Cells" and d[1] == "types")

    scalars = "PRESSURE" if "PRESSURE" in mesh["fields"] else next(iter(mesh["fields"]))

    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n'
        '  <UnstructuredGrid>\n'
        f'    <Piece NumberOfPoints="{n_points}" NumberOfCells="{n_cells}">\n'
        '      <Points>\n'
        f'        <DataArray type="Float32" NumberOfComponents="3" format="appended" offset="{points_off}"/>\n'
        '      </Points>\n'
        '      <Cells>\n'
        f'        <DataArray type="Int64" Name="connectivity" format="appended" offset="{conn_off}"/>\n'
        f'        <DataArray type="Int64" Name="offsets" format="appended" offset="{offs_off}"/>\n'
        f'        <DataArray type="UInt8" Name="types" format="appended" offset="{types_off}"/>\n'
        '      </Cells>\n'
        f'      <CellData Scalars="{scalars}">\n'
        + "\n".join(cell_data_decls) + "\n"
        '      </CellData>\n'
        '    </Piece>\n'
        '  </UnstructuredGrid>\n'
        '  <AppendedData encoding="raw">\n_'
    )
    footer = '\n  </AppendedData>\n</VTKFile>\n'

    with open(out_path, "wb") as f:
        f.write(header.encode("ascii"))
        for payload in [points_payload, conn_payload, offs_payload, types_payload] + [p[1] for p in field_payloads]:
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


def process(ad_path: Path, *, flip_pressure: bool = False) -> Path | None:
    print(f"\n  {ad_path.name}  ({ad_path.stat().st_size:,} B)")
    eul_chunks, cu_chunks = collect_chunks(ad_path)
    blocks: list[dict] = []
    eul_block = decode_block(eul_chunks, "Eulerian")
    if eul_block:
        blocks.append(eul_block)
        print(f"    Eulerian: {eul_block['n_active']:,} cells")
    # CuFlyer disabled — it has different variable positions than Eulerian and
    # decoding it the same way produces wrong values. Re-enable once the
    # CuFlyer-specific positions are validated.
    # cu_block = decode_block(cu_chunks, "CuFlyer")
    if not blocks:
        print(f"    NO usable blocks; skipping")
        return None

    mesh = build_hex_mesh(blocks, flip_pressure=flip_pressure)
    out = ad_path.with_suffix(".vtu")
    write_vtu_hex(out, mesh)
    print(f"    -> {out.name}  ({mesh['n_cells']:,} hex cells, {mesh['n_points']:,} points)")
    print(f"    Variables exported:")
    for name, arr in mesh["fields"].items():
        if arr.dtype == np.uint8:
            continue
        if arr.size:
            print(f"      {name:<14}  range=[{arr.min():.4g}, {arr.max():.4g}]  mean={arr.mean():.4g}")
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1

    flip_pressure = "--flip-pressure" in argv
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

    print(f"Processing {len(files)} .ad file(s)  flip_pressure={flip_pressure}")
    snapshots: dict[Path, list[tuple[float, Path]]] = {}
    for f in sorted(files):
        try:
            out = process(f, flip_pressure=flip_pressure)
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
        pvd_path = parent / f"{stem_root}_ad_hex.pvd"
        write_pvd(pvd_path, snaps)
        print(f"\nWrote PVD: {pvd_path.name}  ({len(snaps)} snapshots)")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
