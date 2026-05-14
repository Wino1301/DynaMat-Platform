"""Scan a full-state .ad restart file for all field-sized chunks and label them.

The .ad file is the binary restart with full simulation state at the given cycle.
Looks for ASCII variable name markers + zlib-compressed payloads of size
matching the Eulerian cell count (2,028,000) or padded buffer (2,196,608).
"""
import sys
import zlib
import re
from pathlib import Path
import numpy as np


EUL_CELLS = 260 * 260 * 30   # 2,028,000
EUL_NODES = 261 * 261 * 31   # 2,111,751
EUL_BUFFER = 262 * 262 * 32  # 2,196,608


def find_zlib(data, start=0, end=None):
    out, i = [], start
    end = len(data) if end is None else end
    while i < end:
        i = data.find(b"\x78\x9c", i, end)
        if i < 0: return out
        out.append(i); i += 1


def find_var_markers(data):
    """Find Autodyn-style variable name markers."""
    pat = re.compile(rb"[A-Z][A-Z0-9. \-]{4,29}\x00")
    out = []
    for m in pat.finditer(data):
        s = m.group()[:-1].decode("ascii", "replace").strip()
        if not (5 <= len(s) <= 28):
            continue
        if not any(c.isalpha() for c in s):
            continue
        out.append((m.start(), s))
    return out


def main(path):
    p = Path(path)
    print(f"=== {p.name} ({p.stat().st_size:,} B) ===\n")
    data = p.read_bytes()

    # Find ascii markers
    markers = find_var_markers(data)
    interesting = ["PRESSURE", "DENSITY", "X-VELOCITY", "Y-VELOCITY", "Z-VELOCITY",
                   "X-VEL", "Y-VEL", "Z-VEL", "TEMPERATURE", "MIS.STRESS", "YLD.STRESS",
                   "STRESS", "STRAIN", "ENERGY", "VOLUME", "MASS", "VOID", "MATERIAL",
                   "MAT.LOC", "GEOMETRY", "EFF.STN"]
    print(f"=== Variable name markers (filtered to known ones) ===")
    found_set = {}
    for off, txt in markers:
        if any(k in txt for k in interesting):
            print(f"  off={off:>12,}  {txt!r}")
            found_set[txt] = off

    # zlib offsets
    zoffs = find_zlib(data)
    print(f"\nzlib candidate offsets: {len(zoffs):,}")

    # Decompress big chunks
    chunks = []
    print("Decompressing... ", end="", flush=True)
    for off in zoffs:
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+50_000_000]))
        except zlib.error:
            continue
        if len(d) >= 1_000_000:
            chunks.append((off, len(d), d))
    print(f"got {len(chunks)} big chunks\n")

    # Tag size matches and find nearest preceding marker
    print(f"{'#':>3}  {'offset':>12}  {'decomp':>11}  {'n_f64':>10}  {'min':>12}  {'max':>12}  {'mean':>12}  {'preceding label':<24}  {'note'}")
    print("-" * 175)
    for i, (off, sz, d) in enumerate(chunks):
        # Read as f64 first; many shock variables are f32 stored in chunks of 4-byte multiples
        n64 = sz // 8
        n32 = sz // 4
        arr64 = np.frombuffer(d[:n64*8], dtype="<f8")
        arr32 = np.frombuffer(d[:n32*4], dtype="<f4")
        # Pick the interpretation with finite, plausible range
        f32_finite = np.isfinite(arr32) & (np.abs(arr32) < 1e30)
        f64_finite = np.isfinite(arr64) & (np.abs(arr64) < 1e30)
        if f64_finite.sum() > 100 and abs(arr64[f64_finite].max()) > 1e-30:
            arr, dt = arr64, "f64"
        else:
            arr, dt = arr32, "f32"
        finite = np.isfinite(arr) & (np.abs(arr) < 1e30)
        sub = arr[finite]
        if len(sub) == 0:
            mn = mx = mean_v = 0.0
        else:
            mn, mx, mean_v = float(sub.min()), float(sub.max()), float(sub.mean())

        # Find nearest preceding marker
        label = ""
        for moff, mt in markers:
            if moff < off:
                label = mt
            else:
                break

        # Recognize size
        note = ""
        n_for_note = n64 if dt == "f64" else n32
        for n_target, name in [
            (EUL_BUFFER, "EulBuf 2196608"),
            (EUL_NODES, "EulNodes 2111751"),
            (EUL_CELLS, "EulCells 2028000"),
            (1_000_000, "1M (subset)"),
        ]:
            if n_for_note == n_target:
                note = f"<<< {name} {dt}"
                break
        if not note and dt == "f32" and n32 == 4_000_000:
            note = "<<< 4M f32"

        print(f"{i:>3}  {off:>12,}  {sz:>11,}  {n_for_note:>10,}  {mn:>12.4g}  {mx:>12.4g}  {mean_v:>12.4g}  {label:<24}  {note}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
