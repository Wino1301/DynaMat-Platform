"""Decode .ad restart file -> ParaView VTU (unstructured grid of point cells).

The .ad PRESSURE / DENSITY / VELOCITY / etc. values are stored per Lagrange
tracker particle (~74k particles per cycle), with explicit (X, Y, Z) positions
for each particle. Particles move slightly between cycles due to shock loading.

Exporting as VTU lets ParaView render the trackers as a point cloud animated
through time, with all variables available as named PointData arrays.

Mapping (from value-range analysis at cycle 25):
  pos 0/1/2 = X, Y, Z coords (with sentinel for empty AME slots)
  pos 3..N = variables in some order. We use POSITIONAL names ("var_03" etc.)
  and let the user identify by inspecting in ParaView.

Known identifications (validated by value range + units in .prt):
  pos 3  = X-VELOCITY (m/s, range ~ +/- a few hundred)
  pos 4  = Y-VELOCITY (m/s)
  pos 5  = Z-VELOCITY (m/s, mostly positive in impact direction)
  pos 11 = PRESSURE (positive Autodyn convention, GPa)
  pos 14 = DENSITY (kg/mm^3)
  pos 17 = SOUND_SPEED (m/s)

Usage:
  python export_ad_vtu.py file.ad
  python export_ad_vtu.py 'glob:*.ad'
"""
import sys
import struct
import zlib
import glob as glob_mod
import re
from pathlib import Path
import numpy as np


SENTINEL_THRESHOLD = 1e10

# Best-effort variable labels by chunk position. Unknown ones get var_NN.
VAR_LABELS: dict[int, str] = {
    3:  "X_VELOCITY",
    4:  "Y_VELOCITY",
    5:  "Z_VELOCITY",
    11: "PRESSURE",
    14: "DENSITY",
    17: "SOUND_SPEED",
}


def collect_eul_chunks(ad_path: Path) -> list[bytes]:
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


def decode(ad_path: Path) -> dict:
    chunks = collect_eul_chunks(ad_path)
    if len(chunks) < 4:
        raise ValueError(f"{ad_path.name}: need >=4 Eulerian chunks, got {len(chunks)}")

    x = np.frombuffer(chunks[0], dtype="<f8")
    y = np.frombuffer(chunks[1], dtype="<f8")
    z = np.frombuffer(chunks[2], dtype="<f8")
    active = (
        (np.abs(x) < SENTINEL_THRESHOLD)
        & (np.abs(y) < SENTINEL_THRESHOLD)
        & (np.abs(z) < SENTINEL_THRESHOLD)
    )
    n_active = int(active.sum())

    # Decode each variable chunk
    fields: dict[str, np.ndarray] = {}
    for v_idx in range(3, len(chunks)):
        var = np.frombuffer(chunks[v_idx], dtype="<f8")[active]
        label = VAR_LABELS.get(v_idx, f"var_{v_idx:02d}")
        fields[label] = var.astype(np.float32)

    return {
        "n_active": n_active,
        "n_vars": len(fields),
        "x": x[active].astype(np.float32),
        "y": y[active].astype(np.float32),
        "z": z[active].astype(np.float32),
        "fields": fields,
    }


def write_vtu_points(out_path: Path, decoded: dict) -> None:
    """Write a VTU file as point cloud (each tracker = 1 vertex cell).

    File structure: header + appended-binary block with size-prefixed payloads.
    """
    n = decoded["n_active"]
    points = np.column_stack([decoded["x"], decoded["y"], decoded["z"]]).astype(np.float32).ravel()
    point_payload = points.tobytes()

    # Each cell = 1 vertex pointing to one point
    connectivity = np.arange(n, dtype=np.int64).tobytes()
    offsets = np.arange(1, n + 1, dtype=np.int64).tobytes()
    cell_types = np.full(n, 1, dtype=np.uint8).tobytes()  # 1 = VTK_VERTEX

    point_data_payloads: list[tuple[str, bytes]] = []
    point_data_decls: list[str] = []
    running_off = 0

    # First DataArray: Points
    points_off = running_off
    running_off += 8 + len(point_payload)

    # Cells
    conn_off = running_off
    running_off += 8 + len(connectivity)
    offs_off = running_off
    running_off += 8 + len(offsets)
    types_off = running_off
    running_off += 8 + len(cell_types)

    # Variables
    for name, arr in decoded["fields"].items():
        payload = arr.astype(np.float32).tobytes()
        point_data_payloads.append((name, payload))
        point_data_decls.append(
            f'        <DataArray type="Float32" Name="{name}" format="appended" offset="{running_off}"/>'
        )
        running_off += 8 + len(payload)

    var_names = list(decoded["fields"].keys())
    scalars = "PRESSURE" if "PRESSURE" in var_names else var_names[0]

    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n'
        '  <UnstructuredGrid>\n'
        f'    <Piece NumberOfPoints="{n}" NumberOfCells="{n}">\n'
        '      <Points>\n'
        f'        <DataArray type="Float32" NumberOfComponents="3" format="appended" offset="{points_off}"/>\n'
        '      </Points>\n'
        '      <Cells>\n'
        f'        <DataArray type="Int64" Name="connectivity" format="appended" offset="{conn_off}"/>\n'
        f'        <DataArray type="Int64" Name="offsets" format="appended" offset="{offs_off}"/>\n'
        f'        <DataArray type="UInt8" Name="types" format="appended" offset="{types_off}"/>\n'
        '      </Cells>\n'
        f'      <PointData Scalars="{scalars}">\n'
        + "\n".join(point_data_decls) + "\n"
        '      </PointData>\n'
        '    </Piece>\n'
        '  </UnstructuredGrid>\n'
        '  <AppendedData encoding="raw">\n_'
    )
    footer = '\n  </AppendedData>\n</VTKFile>\n'

    with open(out_path, "wb") as f:
        f.write(header.encode("ascii"))
        # Write payloads in declared offset order:
        # points -> connectivity -> offsets -> cell_types -> [var payloads...]
        for payload in [point_payload, connectivity, offsets, cell_types] + [p for _, p in point_data_payloads]:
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


def process(ad_path: Path) -> Path:
    print(f"\n  {ad_path.name}  ({ad_path.stat().st_size:,} B)")
    d = decode(ad_path)
    print(f"    active particles: {d['n_active']:,}")
    print(f"    variables: {d['n_vars']}")
    print(f"    extent: X[{d['x'].min():.2f}, {d['x'].max():.2f}]  "
          f"Y[{d['y'].min():.2f}, {d['y'].max():.2f}]  "
          f"Z[{d['z'].min():.2f}, {d['z'].max():.2f}] mm")
    out = ad_path.with_suffix(".vtu")
    write_vtu_points(out, d)
    print(f"    -> {out.name}")
    # quick variable summary
    for name, arr in d["fields"].items():
        if arr.size:
            print(f"      {name:<14}  range=[{arr.min():.4g}, {arr.max():.4g}]  mean={arr.mean():.4g}")
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1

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

    print(f"Processing {len(files)} .ad file(s)")
    snapshots: dict[Path, list[tuple[float, Path]]] = {}
    for f in sorted(files):
        try:
            out = process(f)
        except Exception as e:
            print(f"  {f.name}: ERROR {e}")
            continue
        m = _CYCLE_RE.search(f.stem)
        if m:
            cycle = int(m.group(1))
            snapshots.setdefault(out.parent, []).append((float(cycle), out))

    for parent, snaps in snapshots.items():
        snaps.sort(key=lambda kv: kv[0])
        stem_root = _CYCLE_RE.sub("", snaps[0][1].stem)
        pvd_path = parent / f"{stem_root}_ad_vars.pvd"
        write_pvd(pvd_path, snaps)
        print(f"\nWrote PVD: {pvd_path.name}  ({len(snaps)} snapshots, time = cycle index)")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
