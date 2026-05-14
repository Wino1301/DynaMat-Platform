"""Find every field-sized chunk in a cycle .adres file and the variable label
adjacent to each. The goal: determine if pressure is stored on:
  (a) ~1M cells in one chunk (we previously thought) -> point cloud option
  (b) 2,223,962 nodes split across multiple chunks  -> full volume option
  (c) 2,128,000 cells (Eulerian + Flyer)             -> full volume option

A "field chunk" is any decompressed chunk >= 100k bytes. Smaller chunks are
metadata/headers.

Usage: python scan_adres_field_chunks.py <path_to_.adres>
"""
import sys
import zlib
import gc
import re
from pathlib import Path
from collections import Counter
import numpy as np


EUL_NODES   = 261 * 261 * 31  # 2,111,751
FLY_NODES   = 101 * 101 * 11  # 112,211
TOTAL_NODES = EUL_NODES + FLY_NODES  # 2,223,962
EUL_CELLS   = 260 * 260 * 30  # 2,028,000
FLY_CELLS   = 100 * 100 * 10  # 100,000
TOTAL_CELLS = EUL_CELLS + FLY_CELLS  # 2,128,000


def find_zlib_offsets(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0:
            return out
        out.append(i)
        i += 1


def safe_decompress(data, offset, max_input=8_000_000):
    try:
        return zlib.decompressobj().decompress(bytes(memoryview(data)[offset:offset + max_input]))
    except zlib.error:
        return None


def find_text_markers(data):
    pat = re.compile(rb"[A-Z][A-Z0-9. \-]{5,30}")
    out = []
    for m in pat.finditer(data):
        s = m.group().rstrip().decode("ascii", "replace")
        if 6 <= len(s) <= 24 and any(c.isalpha() for c in s):
            out.append((m.start(), s))
    return out


def main(path):
    p = Path(path)
    print(f"File: {p.name}  ({p.stat().st_size:,} B)")
    data = p.read_bytes()
    zoffs = find_zlib_offsets(data)
    print(f"zlib candidates: {len(zoffs):,}")

    # Markers
    markers = find_text_markers(data)
    interesting_set = set([
        "PRESSURE", "X-VELOCITY", "Y-VELOCITY", "Z-VELOCITY",
        "X-VEL", "Y-VEL", "Z-VEL", "DENSITY", "VOLUME",
        "P.STRESS.1", "P.STRESS.2", "P.STRESS.3",
        "STRESS TXX", "STRESS TYY", "STRESS TZZ",
        "STRESS TXY", "STRESS TYZ", "STRESS TZX",
        "MIS.STRESS", "YLD.STRESS", "TEMPERATURE",
        "STRAIN.E", "MASS", "NODE-MASS", "EDGE.MASS",
    ])
    interesting = [(off, txt) for off, txt in markers
                   if any(k in txt for k in interesting_set)]
    print(f"Variable name markers found: {len(interesting)}")

    print("\nDecompressing all chunks ...")
    chunks = []  # (offset, decompressed_size, decompressed_data)
    for k, off in enumerate(zoffs):
        d = safe_decompress(data, off, 8_000_000)
        if d is None or len(d) < 1000:
            continue
        chunks.append((off, len(d), d))
        if (k + 1) % 100 == 0:
            print(f"  decoded {len(chunks)}/{k+1} candidates", flush=True)
            gc.collect()
    gc.collect()
    print(f"\nTotal field-sized chunks (>=1000 B): {len(chunks)}")

    # Size histogram (only big ones)
    print("\n=== Field-sized chunk inventory ===")
    print(f"{'#':>4}  {'offset':>12}  {'size':>10}  {'n_f32':>10}  {'min':>12}  {'max':>12}  {'preceding label':<30}")
    print("-" * 120)
    for i, (off, sz, d) in enumerate(chunks):
        if sz < 100_000:
            continue
        # Find nearest preceding label
        label = ""
        for m_off, m_txt in markers:
            if m_off < off:
                label = m_txt
            else:
                break
        # Quick numeric stats
        n = sz // 4
        try:
            arr = np.frombuffer(d[:n*4], dtype="<f4")
            mn, mx = float(arr.min()), float(arr.max())
        except Exception:
            mn = mx = float("nan")
        print(f"{i:>4}  {off:>12,}  {sz:>10,}  {n:>10,}  {mn:>12.4g}  {mx:>12.4g}  {label}")

    # Tally sizes
    sizes = Counter(sz for _, sz, _ in chunks)
    print(f"\n=== Top field-chunk sizes (>=100k) ===")
    for sz, cnt in sorted(sizes.items(), key=lambda kv: -kv[0])[:20]:
        if sz < 100_000:
            continue
        n_f32 = sz // 4
        match = ""
        for n_target, name in [
            (TOTAL_NODES, "Total nodes (2,223,962)"),
            (EUL_NODES, "Eulerian nodes (2,111,751)"),
            (TOTAL_CELLS, "Total cells (2,128,000)"),
            (EUL_CELLS, "Eulerian cells (2,028,000)"),
            (1_000_000, "1M (subset?)"),
        ]:
            if n_f32 == n_target:
                match = f"<<< {name}"
            elif sz - 8 == n_target * 4:
                match = f"<<< {name} f32+8B header"
        print(f"  size={sz:>10,}  count={cnt:>4}  n_f32={n_f32:>10,}  total_n_f32={cnt*n_f32:>12,}  {match}")

    # Sum total f32 values across field chunks (>=100k)
    total_n = sum((sz // 4) for _, sz, _ in chunks if sz >= 100_000)
    print(f"\nSum of f32 values across all field-chunks (>=100k): {total_n:,}")
    print(f"  vs Total cells (2,128,000): ratio {total_n/TOTAL_CELLS:.2f}x")
    print(f"  vs Total nodes (2,223,962): ratio {total_n/TOTAL_NODES:.2f}x")

    # Report all unique 4M chunks (likely PRESSURE-class)
    print(f"\n=== Chunks with size 4,000,000 (1M f32, candidate per-variable) ===")
    for i, (off, sz, d) in enumerate(chunks):
        if sz != 4_000_000:
            continue
        arr = np.frombuffer(d, dtype="<f4")
        # find nearest preceding marker
        label = ""
        for m_off, m_txt in markers:
            if m_off < off:
                label = m_txt
            else:
                break
        nz = int(np.sum(np.abs(arr) > 1e-12))
        print(f"  #{i:<4}  off={off:>12,}  min={arr.min():.4g}  max={arr.max():.4g}  "
              f"mean={arr.mean():.4g}  nonzero={nz:,}  label='{label}'")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
