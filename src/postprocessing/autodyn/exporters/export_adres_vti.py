"""Decode .adres files (cycle snapshots, FULL specimen) and export to VTI.

Format (validated for cycle 125):
  - Flat zlib chunks of 4,000,000 bytes (= 1M f32 values).
  - Coord chunks identified by value range:
       X-coord: range [-6.5, +6.5], symmetric mean ~0
       Y-coord: range [-6.5, +6.5], symmetric mean ~0
       Z-coord: range [-0.1, +1.4]
  - 1M values per chunk -> ~10 Lagrange trackers per Eulerian cell.
  - 261x261x31 = 2,111,751 nodes, but only ~91k cells are material-filled.

Pipeline:
  1. Find first 3 coord chunks by range.
  2. Snap each tracker (X, Y, Z) to its Eulerian cell on a 260x260x30 grid.
  3. Average multiple trackers per cell (mean) for each variable.
  4. Write VTI with NaN/0 for empty cells + Active mask.

Variable identification (cycle 125 .adres, by value range):
  - PRESSURE: chunk with range [~-1, ~+8] GPa, peak around +7.67
  - SOUND_SPEED: range [0, ~6800]
  - X/Y/Z VELOCITY: range +/- a few hundred m/s

Usage:
  python export_adres_vti.py file.adres [--flip-pressure]
  python export_adres_vti.py 'glob:*.adres' [--flip-pressure]
"""
import sys
import zlib
import glob as glob_mod
import re
from pathlib import Path
import numpy as np


# Eulerian grid (matches .adf GEOMETRY block)
ORIGIN = (-6.5, -6.5, -0.1)
SPACING = (0.05, 0.05, 0.05)
NI, NJ, NK = 260, 260, 30  # cells

SENTINEL_THRESHOLD = 1e9


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def decode_all(data):
    chunks = []
    for off in find_zlib(data):
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= 500_000:
            chunks.append((off, d))
    chunks.sort()
    return chunks


def classify_chunk(arr: np.ndarray) -> str:
    """Tag a chunk by value range AND uniqueness.

    Coord chunks live on a structured grid (~261 or 31 unique values).
    Stress / pressure / velocity chunks are continuous (many unique values).
    """
    fin = (np.abs(arr) < 1e9) & np.isfinite(arr)
    sub = arr[fin]
    if not sub.size:
        return "empty"
    mn, mx, mean = float(sub.min()), float(sub.max()), float(sub.mean())
    n_unique_coarse = len(np.unique(np.round(sub, 1)))  # 0.1 mm precision
    n_unique = len(np.unique(np.round(sub, 3)))

    # COORDINATE CHUNKS: range matches Eulerian grid AND limited unique values
    # at coarse precision (sub-cell tracker variation allowed)
    if n_unique_coarse <= 145:  # 130 X-cells * some buffer
        if -6.6 <= mn <= -6.4 and 6.4 <= mx <= 6.6:
            return "XorY"
        if -0.2 <= mn <= 0.0 and 1.3 <= mx <= 1.5:
            return "Z"

    # CONTINUOUS VARIABLES: many unique values
    # PRESSURE: peak in [6, 15] GPa range (typical shock impact range).
    # Tight upper threshold avoids stress components or rate variables.
    if -2 <= mn <= 1 and 6 <= mx <= 15:
        return "PRESSURE"
    if 0 <= mn and 3000 < mx < 10_000:
        return "SOUND_SPEED"
    if -1500 < mn < -50 and 50 < mx < 1500:
        return "VELOCITY"
    if 0 < mx <= 1.0 and 0 <= mn:
        return "FRACTION"
    return "other"


def decode_adres(adres_path: Path) -> dict:
    data = adres_path.read_bytes()
    chunks = decode_all(data)
    chunks_1M = [(off, d) for off, d in chunks if len(d) == 4_000_000]
    if len(chunks_1M) < 4:
        raise ValueError(f"{adres_path.name}: need >=4 1M chunks, got {len(chunks_1M)}")

    # Tag each chunk
    tags: list[str] = []
    arrays: list[np.ndarray] = []
    for off, d in chunks_1M:
        arr = np.frombuffer(d, dtype="<f4")
        arrays.append(arr)
        tags.append(classify_chunk(arr))

    # Find first X (XorY), then NEXT XorY = Y, then first Z
    x_idx = next((i for i, t in enumerate(tags) if t == "XorY"), None)
    y_idx = next((i for i, t in enumerate(tags) if t == "XorY" and i != x_idx), None)
    z_idx = next((i for i, t in enumerate(tags) if t == "Z"), None)
    if x_idx is None or y_idx is None or z_idx is None:
        raise ValueError(f"{adres_path.name}: could not locate X/Y/Z coord chunks")

    x_raw = arrays[x_idx]
    y_raw = arrays[y_idx]
    z_raw = arrays[z_idx]

    # Active mask
    active = (
        (np.abs(x_raw) < SENTINEL_THRESHOLD)
        & (np.abs(y_raw) < SENTINEL_THRESHOLD)
        & (np.abs(z_raw) < SENTINEL_THRESHOLD)
        & np.isfinite(x_raw) & np.isfinite(y_raw) & np.isfinite(z_raw)
    )
    n_active = int(active.sum())
    x_a = x_raw[active]
    y_a = y_raw[active]
    z_a = z_raw[active]

    # Snap to grid cell index
    i_idx = np.clip(np.round((x_a - ORIGIN[0]) / SPACING[0]).astype(np.int64), 0, NI - 1)
    j_idx = np.clip(np.round((y_a - ORIGIN[1]) / SPACING[1]).astype(np.int64), 0, NJ - 1)
    k_idx = np.clip(np.round((z_a - ORIGIN[2]) / SPACING[2]).astype(np.int64), 0, NK - 1)
    flat_idx = (k_idx * (NJ * NI) + j_idx * NI + i_idx).astype(np.int64)

    n_cells_total = NI * NJ * NK
    counts = np.bincount(flat_idx, minlength=n_cells_total).astype(np.float32)
    safe = np.where(counts > 0, counts, 1.0)
    n_unique_cells = int((counts > 0).sum())

    fields: dict[str, np.ndarray] = {}

    # Active mask as uint8
    active_grid = (counts > 0).astype(np.uint8)
    fields["Active"] = active_grid

    # Identified named variables (best-effort)
    name_for_tag = {
        "PRESSURE":    "PRESSURE",
        "SOUND_SPEED": "SOUND_SPEED",
        "VELOCITY":    None,  # multiple, use positional naming
        "FRACTION":    None,
    }

    # First 3 velocity chunks -> X/Y/Z velocity (in order found)
    vel_count = 0
    pres_assigned = False
    snd_assigned = False
    for i, (tag, arr) in enumerate(zip(tags, arrays)):
        if i in (x_idx, y_idx, z_idx):
            continue
        var_a = arr[active].astype(np.float64)
        sums = np.bincount(flat_idx, weights=var_a, minlength=n_cells_total)
        means = (sums / safe).astype(np.float32)
        means[counts == 0] = np.nan

        if tag == "PRESSURE" and not pres_assigned:
            fields["PRESSURE"] = means
            pres_assigned = True
        elif tag == "SOUND_SPEED" and not snd_assigned:
            fields["SOUND_SPEED"] = means
            snd_assigned = True
        elif tag == "VELOCITY" and vel_count < 3:
            label = ["X_VELOCITY", "Y_VELOCITY", "Z_VELOCITY"][vel_count]
            fields[label] = means
            vel_count += 1

    return dict(
        fields=fields,
        n_active_trackers=n_active,
        n_unique_cells=n_unique_cells,
        x_idx=x_idx, y_idx=y_idx, z_idx=z_idx,
    )


def write_vti(out_path: Path, fields: dict, *, flip_pressure: bool = False) -> None:
    extent = f"0 {NI} 0 {NJ} 0 {NK}"
    origin_s = " ".join(f"{v}" for v in ORIGIN)
    spacing_s = " ".join(f"{v}" for v in SPACING)

    payloads: list[tuple[bytes, str, str]] = []
    running_off = 0
    decls = []
    for name, arr in fields.items():
        if arr.dtype == np.uint8:
            payload = arr.tobytes()
            vtype = "UInt8"
        else:
            a = np.where(np.isnan(arr), 0.0, arr).astype(np.float32)
            if flip_pressure and name == "PRESSURE":
                a = -a
            payload = a.tobytes()
            vtype = "Float32"
        payloads.append((payload, name, vtype))
        decls.append(
            f'        <DataArray type="{vtype}" Name="{name}" format="appended" offset="{running_off}"/>'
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
        for payload, _, _ in payloads:
            f.write(np.array([len(payload)], dtype="<u8").tobytes())
            f.write(payload)
        f.write(footer.encode("ascii"))


_CYCLE_RE = re.compile(r"_0_(\d+)$")


def write_pvd(pvd_path: Path, snapshots: list[tuple[float, Path]]) -> None:
    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
             '  <Collection>']
    for t, snap_path in snapshots:
        rel = snap_path.relative_to(pvd_path.parent).as_posix()
        lines.append(f'    <DataSet timestep="{t:g}" group="" part="0" file="{rel}"/>')
    lines += ['  </Collection>', '</VTKFile>', '']
    pvd_path.write_text("\n".join(lines), encoding="ascii")


def process(adres_path: Path, *, flip_pressure: bool) -> Path | None:
    print(f"\n  {adres_path.name}  ({adres_path.stat().st_size:,} B)")
    try:
        result = decode_adres(adres_path)
    except ValueError as e:
        print(f"    SKIP: {e}")
        return None

    print(f"    trackers: {result['n_active_trackers']:,}")
    print(f"    unique grid cells: {result['n_unique_cells']:,}")
    print(f"    coord chunk indices: X={result['x_idx']} Y={result['y_idx']} Z={result['z_idx']}")

    out = adres_path.with_suffix(".vti")
    write_vti(out, result["fields"], flip_pressure=flip_pressure)
    print(f"    -> {out.name}")
    for name, arr in result["fields"].items():
        if arr.dtype == np.uint8:
            continue
        valid = arr[result["fields"]["Active"].astype(bool)]
        if valid.size:
            print(f"      {name:<14}  range=[{np.nanmin(valid):.4g}, {np.nanmax(valid):.4g}]")
    return out


def main(argv):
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

    print(f"Processing {len(files)} .adres file(s)  flip_pressure={flip_pressure}")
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
        # Use a clean PVD name
        pvd_path = parent / "adres_full_grid.pvd"
        write_pvd(pvd_path, snaps)
        print(f"\nWrote PVD: {pvd_path}  ({len(snaps)} timesteps)")
        print(f"  Open in ParaView: File -> Open -> {pvd_path.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
