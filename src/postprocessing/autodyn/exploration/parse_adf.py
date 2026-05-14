"""Parse Autodyn .adf (Field Output) files.

Structure observed:
  ASCII section labels (e.g. 'GEOMETRY', 'PRESSURE', 'END OF SCALAR FILE')
  followed by one or more zlib-compressed chunks (0x789c).

Each .adf is one time-step snapshot. Per the .prt:
  Eulerian: 261 x 261 x 31 = 2,111,751 nodes  (260 x 260 x 30 = 2,028,000 cells)
  CuFlyer:  101 x 101 x 11 =   112,211 nodes  (100 x 100 x 10 =   100,000 cells)
  Total nodes: 2,223,962
  Units: mm, kg, ms => pressure in GPa, velocity in m/s

Usage:
  python parse_adf.py <file.adf>          # inventory
  python parse_adf.py <file.adf> --extract pressure_t0001.npy
"""
import sys
import zlib
import re
from pathlib import Path
import numpy as np


EUL_NODES = 261 * 261 * 31     # 2,111,751
FLY_NODES = 101 * 101 * 11     #   112,211
TOTAL_NODES = EUL_NODES + FLY_NODES  # 2,223,962
EUL_CELLS = 260 * 260 * 30     # 2,028,000
FLY_CELLS = 100 * 100 * 10     #   100,000
TOTAL_CELLS = EUL_CELLS + FLY_CELLS  # 2,128,000


def find_zlib_offsets(data: bytes) -> list[int]:
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0:
            return out
        out.append(i)
        i += 1


def find_section_labels(data: bytes) -> list[tuple[int, str]]:
    """ASCII section labels: uppercase strings of len 6-30 with letters & spaces.

    Match e.g. 'GEOMETRY', 'PRESSURE', 'X-VELOCITY', 'END OF SCALAR FILE'.
    """
    pat = re.compile(rb"[A-Z][A-Z0-9. \-]{4,40}")
    out = []
    seen = set()
    for m in pat.finditer(data):
        s = m.group().decode("ascii", "replace").rstrip()
        # Skip any with control chars / weird stuff
        if not all(32 <= ord(c) < 127 for c in s):
            continue
        # Must contain a letter
        if not any(c.isalpha() for c in s):
            continue
        # Strip trailing spaces
        s = s.rstrip()
        if len(s) < 5 or len(s) > 30:
            continue
        out.append((m.start(), s))
    return out


def decode_chunk(data: bytes, offset: int, max_input: int = 50_000_000) -> bytes | None:
    try:
        return zlib.decompressobj().decompress(bytes(memoryview(data)[offset:offset + max_input]))
    except zlib.error:
        return None


def stats_f32(d: bytes) -> tuple[float, float, float, int]:
    n = len(d) // 4
    arr = np.frombuffer(d[:n * 4], dtype="<f4")
    finite = np.isfinite(arr) & (np.abs(arr) < 1e30)
    sub = arr[finite]
    if len(sub) == 0:
        return 0.0, 0.0, 0.0, 0
    return float(sub.min()), float(sub.max()), float(sub.mean()), int(finite.sum())


def stats_f64(d: bytes) -> tuple[float, float, float, int]:
    n = len(d) // 8
    arr = np.frombuffer(d[:n * 8], dtype="<f8")
    finite = np.isfinite(arr) & (np.abs(arr) < 1e30)
    sub = arr[finite]
    if len(sub) == 0:
        return 0.0, 0.0, 0.0, 0
    return float(sub.min()), float(sub.max()), float(sub.mean()), int(finite.sum())


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1

    path = Path(argv[1])
    print(f"File: {path.name}  ({path.stat().st_size:,} B)")
    data = path.read_bytes()

    # Locate ASCII section labels
    labels = find_section_labels(data)
    print(f"\n=== ASCII section labels found ({len(labels)}) ===")
    for off, txt in labels:
        print(f"  {off:>10,}  {txt!r}")

    # Locate zlib chunks
    zoffs = find_zlib_offsets(data)
    print(f"\n=== zlib offsets: {len(zoffs)} ===")

    # Decompress each, classify
    print(f"\n{'#':>3}  {'offset':>10}  {'comp_size':>10}  {'decomp':>11}  {'nearest_label':<25}  {'f32_min':>12}  {'f32_max':>12}  {'f32_mean':>12}  {'f64_min':>12}  {'f64_max':>12}  {'note'}")
    print("-" * 175)

    chunks = []
    for off in zoffs:
        # Determine end (next zlib offset) but cap at 50MB
        d = decode_chunk(data, off)
        if d is None or len(d) < 64:
            continue
        chunks.append((off, d))

    for i, (off, d) in enumerate(chunks):
        # Find nearest preceding label
        label = ""
        for lo, lt in labels:
            if lo < off:
                label = lt
            else:
                break
        s32 = stats_f32(d)
        s64 = stats_f64(d)
        # Recognize size patterns
        n32 = len(d) // 4
        n64 = len(d) // 8
        note = ""
        for n_target, name in [
            (TOTAL_NODES, "TotalNodes"),
            (EUL_NODES, "EulNodes"),
            (FLY_NODES, "FlyNodes"),
            (TOTAL_CELLS, "TotalCells"),
            (EUL_CELLS, "EulCells"),
            (FLY_CELLS, "FlyCells"),
            (3 * TOTAL_NODES, "3*TotalNodes"),
            (3 * EUL_NODES, "3*EulNodes"),
        ]:
            if n32 == n_target:
                note = f"<<< n_f32={name}"
                break
            if n64 == n_target:
                note = f"<<< n_f64={name}"
                break
        print(f"{i:>3}  {off:>10,}  {len(data) - off if i == len(chunks)-1 else (chunks[i+1][0] - off):>10,}  "
              f"{len(d):>11,}  {label:<25}  "
              f"{s32[0]:>12.4g}  {s32[1]:>12.4g}  {s32[2]:>12.4g}  "
              f"{s64[0]:>12.4g}  {s64[1]:>12.4g}  {note}")

    print(f"\n=== Size matches ===")
    print(f"  Eulerian nodes (261*261*31): {EUL_NODES:,}")
    print(f"  CuFlyer  nodes (101*101*11): {FLY_NODES:,}")
    print(f"  Total nodes:                 {TOTAL_NODES:,}")
    print(f"  Eulerian cells:              {EUL_CELLS:,}")
    print(f"  CuFlyer  cells:              {FLY_CELLS:,}")
    print(f"  Total cells:                 {TOTAL_CELLS:,}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
