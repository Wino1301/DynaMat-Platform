"""Export Autodyn .adf pressure field to ParaView VTI/VTR + PVD time series.

The .adf series is partially self-describing:
  - The cycle-0 file (e.g. ..._0001.adf) carries a GEOMETRY block with three
    zlib chunks holding f64 node coordinates for X, Y, Z axes.
  - Subsequent files (..._0002.adf onward) carry only the PRESSURE block and
    reuse the cycle-0 mesh implicitly.
  - PRESSURE block: one zlib chunk, f64 cell-centered, ordered i fastest,
    j middle, k slowest (C-order numpy reshape (NK, NJ, NI)).
  - Inactive cells have magnitude > 1e9 (sentinel ~ -1.111e+11).

Output written per .adf:
  - Uniform mesh -> .vti (ImageData)
  - Non-uniform mesh -> .vtr (RectilinearGrid)
  Each output carries TWO CellData arrays:
    - Pressure (Float32): in GPa. Inactive cells = 0.0 (NOT NaN, which some
      ParaView versions display as 1e38).
    - Active (UInt8): 1 = real material, 0 = inactive/eroded. Threshold by
      Active=1 in ParaView to mask the void.

Output written per directory: <stem>_pressure.pvd (ParaView Data Collection)
that links every snapshot with its physical timestep, so opening the .pvd in
ParaView gives a single time-animated dataset.

Convention:
  Autodyn stores HYDROSTATIC pressure: positive = compression.
  Pass --flip-sign to convert to solid-mech convention (negative = compression).

Usage:
  python export_pressure_vti.py file.adf [--flip-sign] [--time-step DT_MS]
  python export_pressure_vti.py 'glob:*.adf' [--flip-sign] [--time-step 5e-5]
  python export_pressure_vti.py file.adf --inspect              # diagnostic
  python export_pressure_vti.py file.adf --mesh-from cycle0.adf
"""
import sys
import zlib
import re
import glob as glob_mod
from pathlib import Path
import numpy as np


SENTINEL_THRESHOLD = 1e9


def find_zlib_offsets(data: bytes, start: int = 0, end: int | None = None) -> list[int]:
    out, i = [], start
    end = len(data) if end is None else end
    while i < end:
        i = data.find(b"\x78\x9c", i, end)
        if i < 0:
            return out
        out.append(i)
        i += 1


def _decompress_at(data: bytes, off: int, *, max_input: int = 50_000_000) -> bytes | None:
    try:
        return zlib.decompressobj().decompress(bytes(memoryview(data)[off:off + max_input]))
    except zlib.error:
        return None


def read_geometry(adf_path: Path) -> dict | None:
    """Decode GEOMETRY block: three monotonic f64 coord arrays (X, Y, Z).
    Returns None if no GEOMETRY label present."""
    data = adf_path.read_bytes()
    geo_idx = data.find(b"GEOMETRY")
    if geo_idx < 0:
        return None

    pres_idx = data.find(b"PRESSURE")
    end = pres_idx if pres_idx > geo_idx else len(data)
    coord_arrays: list[np.ndarray] = []
    for off in find_zlib_offsets(data, geo_idx, end):
        d = _decompress_at(data, off, max_input=200_000)
        if d is None or len(d) % 8 != 0:
            continue
        arr = np.frombuffer(d, dtype="<f8")
        if 4 <= len(arr) <= 5000 and np.all(np.diff(arr) > 0):
            coord_arrays.append(arr)
        if len(coord_arrays) == 3:
            break

    if len(coord_arrays) != 3:
        return None

    x_nodes, y_nodes, z_nodes = coord_arrays
    dx, dy, dz = np.diff(x_nodes), np.diff(y_nodes), np.diff(z_nodes)
    uniform = (
        np.allclose(dx, dx[0], rtol=1e-5, atol=1e-9)
        and np.allclose(dy, dy[0], rtol=1e-5, atol=1e-9)
        and np.allclose(dz, dz[0], rtol=1e-5, atol=1e-9)
    )
    return dict(
        x_nodes=x_nodes,
        y_nodes=y_nodes,
        z_nodes=z_nodes,
        dims_cells=(len(x_nodes) - 1, len(y_nodes) - 1, len(z_nodes) - 1),
        uniform=uniform,
        spacing=(float(dx[0]), float(dy[0]), float(dz[0])) if uniform else None,
        origin=(float(x_nodes[0]), float(y_nodes[0]), float(z_nodes[0])),
    )


def find_mesh_source(adf_path: Path) -> Path | None:
    """Find a sibling .adf file in same directory carrying GEOMETRY."""
    stem = adf_path.stem
    parts = stem.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        candidate = adf_path.with_name(f"{parts[0]}_0001.adf")
        if candidate.exists() and candidate != adf_path:
            return candidate
    for sibling in sorted(adf_path.parent.glob("*.adf")):
        if sibling == adf_path:
            continue
        with open(sibling, "rb") as f:
            head = f.read(8192)
        if b"GEOMETRY" in head:
            return sibling
    return None


def read_pressure(adf_path: Path, n_cells: int) -> np.ndarray:
    data = adf_path.read_bytes()
    pres_idx = data.find(b"PRESSURE")
    if pres_idx < 0:
        raise ValueError(f"{adf_path.name}: missing PRESSURE label")
    expected = n_cells * 8
    for off in find_zlib_offsets(data, pres_idx)[:5]:
        d = _decompress_at(data, off)
        if d is not None and len(d) == expected:
            return np.frombuffer(d, dtype="<f8")
    raise ValueError(f"{adf_path.name}: no pressure chunk of size {expected} found")


def parse_adf(adf_path: Path, *, mesh_from: Path | None = None) -> dict:
    mesh = read_geometry(adf_path)
    mesh_source = adf_path
    if mesh is None:
        src = mesh_from or find_mesh_source(adf_path)
        if src is None:
            raise ValueError(
                f"{adf_path.name}: no GEOMETRY block here and no sibling cycle-0 .adf "
                f"found in {adf_path.parent}; pass --mesh-from <file>"
            )
        mesh = read_geometry(src)
        if mesh is None:
            raise ValueError(f"{src.name}: GEOMETRY block could not be decoded")
        mesh_source = src

    NI, NJ, NK = mesh["dims_cells"]
    pressure = read_pressure(adf_path, NI * NJ * NK)
    return {**mesh, "pressure": pressure, "mesh_source": mesh_source}


def _build_arrays(parsed: dict, *, flip_sign: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (pressure_f32, active_u8). Inactive cells -> P=0, Active=0."""
    raw = parsed["pressure"]
    active = (np.abs(raw) < SENTINEL_THRESHOLD).astype(np.uint8)
    pressure = np.where(active.astype(bool), raw, 0.0)
    if flip_sign:
        pressure = -pressure
    return pressure.astype(np.float32), active


def write_vti(out_path: Path, parsed: dict, *, flip_sign: bool = False) -> None:
    NI, NJ, NK = parsed["dims_cells"]
    pressure, active = _build_arrays(parsed, flip_sign=flip_sign)
    p_payload = pressure.tobytes()
    a_payload = active.tobytes()

    extent = f"0 {NI} 0 {NJ} 0 {NK}"
    origin = " ".join(f"{x}" for x in parsed["origin"])
    spacing = " ".join(f"{s}" for s in parsed["spacing"])
    p_off = 0
    a_off = p_off + 8 + len(p_payload)

    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n'
        f'  <ImageData WholeExtent="{extent}" Origin="{origin}" Spacing="{spacing}">\n'
        f'    <Piece Extent="{extent}">\n'
        '      <CellData Scalars="Pressure">\n'
        f'        <DataArray type="Float32" Name="Pressure" format="appended" offset="{p_off}"/>\n'
        f'        <DataArray type="UInt8"   Name="Active"   format="appended" offset="{a_off}"/>\n'
        '      </CellData>\n'
        '    </Piece>\n'
        '  </ImageData>\n'
        '  <AppendedData encoding="raw">\n_'
    )
    footer = '\n  </AppendedData>\n</VTKFile>\n'

    with open(out_path, "wb") as f:
        f.write(header.encode("ascii"))
        for payload in (p_payload, a_payload):
            f.write(np.array([len(payload)], dtype="<u8").tobytes())
            f.write(payload)
        f.write(footer.encode("ascii"))


def write_vtr(out_path: Path, parsed: dict, *, flip_sign: bool = False) -> None:
    NI, NJ, NK = parsed["dims_cells"]
    pressure, active = _build_arrays(parsed, flip_sign=flip_sign)
    p_payload = pressure.tobytes()
    a_payload = active.tobytes()
    x_payload = parsed["x_nodes"].astype(np.float32).tobytes()
    y_payload = parsed["y_nodes"].astype(np.float32).tobytes()
    z_payload = parsed["z_nodes"].astype(np.float32).tobytes()

    extent = f"0 {NI} 0 {NJ} 0 {NK}"
    p_off = 0
    a_off = p_off + 8 + len(p_payload)
    x_off = a_off + 8 + len(a_payload)
    y_off = x_off + 8 + len(x_payload)
    z_off = y_off + 8 + len(y_payload)

    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="RectilinearGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n'
        f'  <RectilinearGrid WholeExtent="{extent}">\n'
        f'    <Piece Extent="{extent}">\n'
        '      <CellData Scalars="Pressure">\n'
        f'        <DataArray type="Float32" Name="Pressure" format="appended" offset="{p_off}"/>\n'
        f'        <DataArray type="UInt8"   Name="Active"   format="appended" offset="{a_off}"/>\n'
        '      </CellData>\n'
        '      <Coordinates>\n'
        f'        <DataArray type="Float32" Name="X" format="appended" offset="{x_off}"/>\n'
        f'        <DataArray type="Float32" Name="Y" format="appended" offset="{y_off}"/>\n'
        f'        <DataArray type="Float32" Name="Z" format="appended" offset="{z_off}"/>\n'
        '      </Coordinates>\n'
        '    </Piece>\n'
        '  </RectilinearGrid>\n'
        '  <AppendedData encoding="raw">\n_'
    )
    footer = '\n  </AppendedData>\n</VTKFile>\n'

    with open(out_path, "wb") as f:
        f.write(header.encode("ascii"))
        for payload in (p_payload, a_payload, x_payload, y_payload, z_payload):
            f.write(np.array([len(payload)], dtype="<u8").tobytes())
            f.write(payload)
        f.write(footer.encode("ascii"))


def write_pvd(pvd_path: Path, snapshots: list[tuple[float, Path]]) -> None:
    """ParaView Data Collection: links snapshots into a single time series."""
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        '  <Collection>',
    ]
    for t, snap_path in snapshots:
        rel = snap_path.relative_to(pvd_path.parent).as_posix()
        lines.append(f'    <DataSet timestep="{t:g}" group="" part="0" file="{rel}"/>')
    lines += ['  </Collection>', '</VTKFile>', '']
    pvd_path.write_text("\n".join(lines), encoding="ascii")


_CYCLE_RE = re.compile(r"_(\d+)$")


def _parse_cycle_index(adf_path: Path) -> int | None:
    m = _CYCLE_RE.search(adf_path.stem)
    return int(m.group(1)) if m else None


def process(adf_path: Path, *, flip_sign: bool = False, inspect: bool = False,
            mesh_from: Path | None = None) -> Path | None:
    parsed = parse_adf(adf_path, mesh_from=mesh_from)
    NI, NJ, NK = parsed["dims_cells"]
    raw = parsed["pressure"]
    real = raw[np.abs(raw) < SENTINEL_THRESHOLD]
    sign = -1.0 if flip_sign else 1.0
    n_sentinel = (np.abs(raw) > SENTINEL_THRESHOLD).sum()
    mesh_origin = parsed["mesh_source"].name
    mesh_tag = "self" if mesh_origin == adf_path.name else f"from {mesh_origin}"

    print(
        f"  {adf_path.name}\n"
        f"    mesh ({mesh_tag}): nodes ({NI+1},{NJ+1},{NK+1})  cells ({NI},{NJ},{NK}) = {NI*NJ*NK:,}\n"
        f"    pressure: range [{sign*real.min():.4g}, {sign*real.max():.4g}] GPa  "
        f"inactive cells (Active=0): {n_sentinel:,}"
    )
    if inspect:
        return None

    if parsed["uniform"]:
        out = adf_path.with_suffix(".vti")
        write_vti(out, parsed, flip_sign=flip_sign)
    else:
        out = adf_path.with_suffix(".vtr")
        write_vtr(out, parsed, flip_sign=flip_sign)
    print(f"    -> {out.name}")
    return out


def _expand_args(args: list[str]) -> list[Path]:
    out: list[Path] = []
    for a in args:
        if a.startswith("glob:"):
            out.extend(Path(p) for p in glob_mod.glob(a[5:]))
        else:
            p = Path(a)
            if "*" in str(p) or "?" in str(p):
                out.extend(Path(x) for x in glob_mod.glob(str(p)))
            else:
                out.append(p)
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1

    flip_sign = "--flip-sign" in argv
    inspect = "--inspect" in argv

    mesh_from: Path | None = None
    if "--mesh-from" in argv:
        mfi = argv.index("--mesh-from")
        if mfi + 1 >= len(argv):
            print("--mesh-from requires a path argument")
            return 1
        mesh_from = Path(argv[mfi + 1])

    time_step_ms: float | None = None
    if "--time-step" in argv:
        tsi = argv.index("--time-step")
        if tsi + 1 >= len(argv):
            print("--time-step requires a value (ms per save)")
            return 1
        time_step_ms = float(argv[tsi + 1])

    skip_pvd = "--no-pvd" in argv

    skip = {"--flip-sign", "--inspect", "--no-pvd"}
    args: list[str] = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("--mesh-from", "--time-step"):
            i += 2
            continue
        if a in skip:
            i += 1
            continue
        args.append(a)
        i += 1

    files = _expand_args(args)
    if not files:
        print("No files matched")
        return 1

    print(f"{'Inspecting' if inspect else 'Exporting'} {len(files)} file(s)  flip_sign={flip_sign}"
          + (f"  mesh_from={mesh_from.name}" if mesh_from else "")
          + (f"  time_step_ms={time_step_ms}" if time_step_ms is not None else ""))

    snapshots: dict[Path, list[tuple[float, Path]]] = {}
    for f in sorted(files):
        try:
            out = process(f, flip_sign=flip_sign, inspect=inspect, mesh_from=mesh_from)
        except Exception as e:
            print(f"  {f.name}: ERROR {e}")
            continue
        if out is None or inspect or skip_pvd:
            continue
        cycle = _parse_cycle_index(f)
        if cycle is None:
            print(f"  {f.name}: cannot infer cycle index from filename, skipping PVD entry")
            continue
        # Cycle 1 = t=0; cycle N = (N-1) * dt
        t = (cycle - 1) * (time_step_ms if time_step_ms is not None else 1.0)
        snapshots.setdefault(out.parent, []).append((t, out))

    if inspect or skip_pvd:
        return 0

    for parent, snaps in snapshots.items():
        snaps.sort(key=lambda kv: kv[0])
        # Common stem: strip trailing _NNNN
        stem_root = _CYCLE_RE.sub("", snaps[0][1].stem)
        pvd_path = parent / f"{stem_root}_pressure.pvd"
        write_pvd(pvd_path, snaps)
        unit = "ms" if time_step_ms is not None else "cycle index"
        print(f"\nWrote PVD: {pvd_path}  ({len(snaps)} snapshots; timestep={unit})")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
