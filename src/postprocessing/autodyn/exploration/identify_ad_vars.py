"""Decompress every big record in a .ad file, classify by f64 value range,
and try to map onto the variable dictionary (X-VEL, Y-VEL, Z-VEL, NODE-MASS,
VOLUME, PRESSURE, DENSITY, P.STRESS.1/2/3, STRESS TXX/.../TZX, MIS.STRESS,
YLD.STRESS, VOID FRAC., STRAIN.1/2/12, STRESS.1/2/12, OLDDENSITY, EDGE.MASS,
STRAIN.E, STRAIN EXX/.../EZX).

Hypothesis: big records appear in dictionary order, alternating Eulerian +
CuFlyer per variable. Each variable spans multiple AME chunks (~100k cells
each) for the Eulerian part.
"""
import sys
import struct
import zlib
from pathlib import Path
import numpy as np


SENTINEL = 2.02e11
SENTINEL_THRESHOLD = 1e10


def main(path):
    p = Path(path)
    print(f"=== {p.name} ===")
    data = p.read_bytes()

    # Walk records
    pos = 0; idx = 0
    big_records = []  # (idx, pos, comp_size, body)
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos+4])[0]
        if n == 0 or pos + 8 + n > len(data): break
        body = data[pos+4:pos+4+n]
        if struct.unpack(">I", data[pos+4+n:pos+8+n])[0] != n: break
        if n >= 50_000:
            big_records.append((idx, pos, n, body))
        pos += 8 + n; idx += 1
    print(f"Total records: {idx}")
    print(f"Big records (>=50KB): {len(big_records)}\n")

    # Decompress and classify
    print(f"{'idx':>5}  {'pos':>11}  {'comp':>9}  {'decomp':>10}  {'n_f64':>8}  {'real_min':>11}  {'real_max':>11}  {'real_mean':>11}  {'sent%':>6}  {'guess'}")
    print("-" * 140)

    for i, (r_idx, r_pos, r_comp, r_body) in enumerate(big_records[:120]):
        try:
            d = zlib.decompress(r_body)
        except Exception as e:
            print(f"  rec {r_idx}: zlib error {e}")
            continue

        n_f64 = len(d) // 8
        if n_f64 == 0: continue
        arr = np.frombuffer(d[:n_f64*8], dtype="<f8")
        sent_mask = np.abs(arr) > SENTINEL_THRESHOLD
        real = arr[~sent_mask & np.isfinite(arr)]
        if len(real) == 0:
            mn = mx = mean_v = 0.0
        else:
            mn, mx, mean_v = float(real.min()), float(real.max()), float(real.mean())
        sent_pct = 100 * sent_mask.mean()

        # Heuristic variable guess by range
        guess = ""
        if abs(mn) < 0.01 and abs(mx) < 0.01:
            guess = "ZEROS"
        elif -10 < mn < 0 and 0 < mx < 10 and abs(mean_v) < 5:
            guess = "PRESSURE? (GPa)"
        elif -1500 < mn < -50 and 50 < mx < 1500:
            guess = "VEL? (m/s)"
        elif 0 <= mn and 1e-7 < mx < 1e-4:
            guess = "DENSITY? (kg/mm3)"
        elif 0 < mn and 1e-9 < mx < 1e-5:
            guess = "VOLUME? (mm3)"
        elif 0 <= mn and 1e3 < mx < 1e7:
            guess = "WAVE_SPD? (m/s)"
        elif 0 <= mn and mx <= 1.001:
            guess = "VolFrac/Void/Strain"

        print(f"  {r_idx:>5}  {r_pos:>11,}  {r_comp:>9,}  {len(d):>10,}  {n_f64:>8,}  {mn:>11.4g}  {mx:>11.4g}  {mean_v:>11.4g}  {sent_pct:>5.1f}%  {guess}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
