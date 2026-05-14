"""Find every coordinate triplet in the AME chunk stream.

A coord chunk has 100,000 entries with ~26% sentinel (2.02e+11) values.
Every variable chunk has 0% sentinel rate. So coord chunks stand out.

Group consecutive coord chunks into (X, Y, Z) triplets, then count active
cells per triplet -> total covered = expected total Eulerian active cells.
"""
import sys
import struct
import zlib
from pathlib import Path
import numpy as np


SENTINEL_THRESHOLD = 1e10


def main(path_ad):
    p = Path(path_ad)
    print(f"=== {p.name} ===\n")
    data = p.read_bytes()

    pos = 0; idx = 0
    big_eul = []  # (idx_in_record_stream, decomp_bytes)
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
            if d is not None and len(d) % 8 == 0 and len(d) // 8 == 100_000:
                big_eul.append((idx, d))
        pos += 8 + n; idx += 1

    print(f"Eulerian 100k chunks: {len(big_eul)}\n")

    # Identify coord chunks: ones with significant sentinel population
    coord_positions = []
    print(f"{'pos':>4}  {'rec':>5}  {'sent_pct':>9}  {'real_min':>11}  {'real_max':>11}  {'note'}")
    for i, (r_idx, d) in enumerate(big_eul):
        arr = np.frombuffer(d, dtype="<f8")
        sent = np.abs(arr) > SENTINEL_THRESHOLD
        sent_pct = 100 * sent.mean()
        if sent_pct > 5:  # has sentinels -> likely coord
            real = arr[~sent & np.isfinite(arr)]
            if len(real) > 0:
                mn, mx = float(real.min()), float(real.max())
                # Classify by range
                tag = ""
                if -7 <= mn <= 0 and 0 <= mx <= 7:
                    tag = "X or Y coord"
                elif -1 <= mn <= 0 and 0 <= mx <= 2:
                    tag = "Z coord"
                elif mn < 0 and mx <= 0:
                    tag = "fully-negative coord"
                elif mn >= 0 and mx > 0:
                    tag = "fully-positive coord"
                coord_positions.append((i, r_idx, sent_pct, mn, mx, tag))
                print(f"  {i:>4}  {r_idx:>5}  {sent_pct:>8.1f}%  {mn:>11.4f}  {mx:>11.4f}  {tag}")

    print(f"\nTotal coord-like chunks: {len(coord_positions)}")

    # Group into triplets: assume 3 consecutive coord-like chunks form a triplet
    triplets = []
    i = 0
    while i + 2 < len(coord_positions):
        c1 = coord_positions[i]
        c2 = coord_positions[i+1]
        c3 = coord_positions[i+2]
        # Check if positions are consecutive in big_eul (within 0-2 gap)
        if c2[0] - c1[0] <= 2 and c3[0] - c2[0] <= 2:
            triplets.append((c1, c2, c3))
            i += 3
        else:
            i += 1

    print(f"\n=== Triplets found: {len(triplets)} ===")
    total_active = 0
    for ti, (c1, c2, c3) in enumerate(triplets):
        x = np.frombuffer(big_eul[c1[0]][1], dtype="<f8")
        y = np.frombuffer(big_eul[c2[0]][1], dtype="<f8")
        z = np.frombuffer(big_eul[c3[0]][1], dtype="<f8")
        active = (np.abs(x) < SENTINEL_THRESHOLD) & (np.abs(y) < SENTINEL_THRESHOLD) & (np.abs(z) < SENTINEL_THRESHOLD)
        n_a = int(active.sum())
        total_active += n_a
        x_a = x[active]; y_a = y[active]; z_a = z[active]
        print(f"  Triplet {ti}: chunks at pos {c1[0]}/{c2[0]}/{c3[0]}, recs {c1[1]}/{c2[1]}/{c3[1]}")
        print(f"    n_active={n_a:,}  X[{x_a.min():.3f}, {x_a.max():.3f}]  Y[{y_a.min():.3f}, {y_a.max():.3f}]  Z[{z_a.min():.3f}, {z_a.max():.3f}]")

    print(f"\nTotal active across all triplets: {total_active:,}")
    print(f"Expected from .slb VolFrac analysis: ~163,000")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
