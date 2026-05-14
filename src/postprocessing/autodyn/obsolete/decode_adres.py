"""Decode an Autodyn .adres file (cycle snapshot, full mesh).

Unlike .ad (FORTRAN records, sparse AME), .adres uses flat zlib chunks of
1,000,000 f32 values each. The X/Y/Z coordinates and variable values cover
the FULL Eulerian region (range -6.5 to +6.5 mm in X/Y, -0.1 to +1.4 in Z).

Strategy:
  1. Find all zlib chunks with size 4,000,000 bytes (1M f32) or 4,000,008 (1M
     + 2-int header) or 895,856 (CuFlyer-class).
  2. Identify X/Y/Z coordinate chunks by value range:
     - X chunk: [-6.5, +6.5], symmetric about 0
     - Y chunk: [-6.5, +6.5], symmetric about 0
     - Z chunk: [-0.1, +1.4]
  3. Find a candidate variable (e.g. PRESSURE in [-15, +15] GPa with peak ~8).
  4. Map (X, Y, Z) -> cell index on a structured grid and write VTI.

Usage:
  python decode_adres.py file.adres
"""
import sys
import zlib
from pathlib import Path
import numpy as np


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def decode_chunks(data: bytes, *, min_size: int = 100_000) -> list[tuple[int, bytes]]:
    """Decompress all flat zlib chunks. Returns list of (offset, decomp_bytes)."""
    out: list[tuple[int, bytes]] = []
    for off in find_zlib(data):
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= min_size:
            out.append((off, d))
    out.sort()
    return out


def main(path):
    p = Path(path)
    print(f"=== {p.name}  ({p.stat().st_size:,} B) ===")
    data = p.read_bytes()
    chunks = decode_chunks(data, min_size=500_000)
    print(f"Big chunks: {len(chunks)}\n")

    # Print all chunks: try f32 first
    print(f"{'idx':>4}  {'offset':>10}  {'decomp':>10}  {'n_f32':>10}  {'min':>10}  {'max':>10}  {'mean':>10}  {'note'}")
    for i, (off, d) in enumerate(chunks):
        n_f32 = len(d) // 4
        arr = np.frombuffer(d[:n_f32*4], dtype="<f4")
        finite = np.isfinite(arr) & (np.abs(arr) < 1e10)
        sub = arr[finite]
        if sub.size:
            mn, mx, mean_v = float(sub.min()), float(sub.max()), float(sub.mean())
        else:
            mn = mx = mean_v = 0.0
        note = ""
        # Tag candidates
        if -6.6 <= mn <= -6.4 and 6.4 <= mx <= 6.6 and abs(mean_v) < 0.1 and n_f32 == 1_000_000:
            note = "<<< X or Y coord"
        elif -0.2 <= mn <= 0.0 and 1.3 <= mx <= 1.5 and n_f32 == 1_000_000:
            note = "<<< Z coord"
        elif -10 <= mn <= 0 and 0 <= mx <= 15 and abs(mean_v) < 5 and n_f32 == 1_000_000:
            note = "<<< PRESSURE-like"
        elif n_f32 in (1_000_000, 1_000_002, 671_874, 223_964):
            pass  # known size
        print(f"  {i:>4}  {off:>10,}  {len(d):>10,}  {n_f32:>10,}  {mn:>10.4g}  {mx:>10.4g}  {mean_v:>10.4g}  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
