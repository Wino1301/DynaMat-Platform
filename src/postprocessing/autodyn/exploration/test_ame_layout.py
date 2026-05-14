"""Test the hypothesis that AME chunks are contiguous slices of cell space.

Strategy:
  1. Walk records, extract every big Eulerian record (n_f64 = 100,000)
  2. Decompress and look for PRESSURE-class values (range -10..+10 GPa)
  3. Concatenate all pressure-class chunks in file order into a flat array
  4. Pad/truncate to 2,028,000 cells, reshape to (NK, NJ, NI) = (30, 260, 260)
  5. Plot a midplane slice and compare to .adf pressure
"""
import sys
import struct
import zlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def main(path_ad, path_adf=None):
    p = Path(path_ad)
    print(f"=== {p.name} ===\n")
    data = p.read_bytes()

    # Walk records, find data block (records starting at first big chunk)
    pos = 0; idx = 0
    big_eul = []  # (idx, decompressed bytes)
    big_cu = []
    in_data = False
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos+4])[0]
        if n == 0 or pos + 8 + n > len(data): break
        body = data[pos+4:pos+4+n]
        if struct.unpack(">I", data[pos+4+n:pos+8+n])[0] != n: break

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
                    big_eul.append((idx, d))
                elif n_f64 == 24_848:
                    big_cu.append((idx, d))
        pos += 8 + n; idx += 1

    print(f"Eulerian 100k chunks: {len(big_eul)}")
    print(f"CuFlyer 24,848 chunks: {len(big_cu)}\n")

    # Identify pressure-class chunks: range ±15 GPa, no sentinels
    pressure_chunks = []
    for i, (r_idx, d) in enumerate(big_eul):
        arr = np.frombuffer(d, dtype="<f8")
        finite = np.isfinite(arr) & (np.abs(arr) < 1e10)
        if finite.sum() < 100:
            continue
        sub = arr[finite]
        mn, mx = float(sub.min()), float(sub.max())
        # Pressure window: peak compressive ~-8 GPa OR positive ~8 GPa
        is_pressure_neg = -15 <= mn <= -1 and mx <= 1
        is_pressure_pos = mn >= -1 and 1 <= mx <= 15
        is_zero = abs(mn) < 0.01 and abs(mx) < 0.01
        if is_pressure_neg or is_pressure_pos:
            pressure_chunks.append((i, r_idx, arr, mn, mx))
        elif is_zero:
            pressure_chunks.append((i, r_idx, arr, 0.0, 0.0))

    print(f"Candidate Eulerian pressure-or-zero chunks: {len(pressure_chunks)}")
    print(f"\nFirst 30 candidates with stats:")
    print(f"{'pos':>4}  {'rec':>4}  {'min':>10}  {'max':>10}")
    for cand in pressure_chunks[:30]:
        i, r_idx, arr, mn, mx = cand
        print(f"  {i:>4}  {r_idx:>4}  {mn:>10.4g}  {mx:>10.4g}")

    # Hypothesis: take every Eulerian chunk in order, concatenate, reshape, plot
    # First: try the FULL stream (all 100k chunks) to see how many we have total
    print(f"\n\nTotal big_eul chunks: {len(big_eul)}")
    print(f"Expected for full Eulerian: {2_028_000 / 100_000} chunks = 21")
    print(f"With ALL variables and 21 chunks/var, expected total: 25 vars * 21 = 525 chunks")

    # Pick a candidate variable: identify by index pattern
    # If pressure is the 6th variable and each variable is N chunks, locate it
    # For now, brute-force: try various stride/start combinations
    # Look at value ranges sequentially
    print(f"\n=== Big_eul value range scan (Eul chunks only, in record order) ===")
    print(f"{'pos':>4}  {'rec':>5}  {'min':>10}  {'max':>10}  {'n_finite':>10}")
    for i, (r_idx, d) in enumerate(big_eul[:60]):
        arr = np.frombuffer(d, dtype="<f8")
        finite = np.isfinite(arr) & (np.abs(arr) < 1e10)
        sub = arr[finite]
        mn = float(sub.min()) if len(sub) else 0.0
        mx = float(sub.max()) if len(sub) else 0.0
        print(f"  {i:>4}  {r_idx:>5}  {mn:>10.4g}  {mx:>10.4g}  {finite.sum():>10,}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
