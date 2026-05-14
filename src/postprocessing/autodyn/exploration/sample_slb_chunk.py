"""Extract first 22 large chunks from parts.slb_eulerianme and report stats.
Identify which variable each is by value range:
  PRESSURE  ~ [-1, 8] GPa
  DENSITY   ~ [0, 10] g/cm^3
  TEMPERATURE > 0
  X/Y/Z VEL ~ +/- 1000 m/s
  STRAIN    ~ [-1, 1]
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


def main(path, n_to_sample=30):
    p = Path(path)
    print(f"File: {p.name}  ({p.stat().st_size:,} B)")
    data = p.read_bytes()
    zoffs = find_zlib(data)
    print(f"zlib candidates: {len(zoffs):,}\n")

    print(f"{'#':>3}  {'offset':>12}  {'size':>12}  {'n_f64':>10}  {'min':>14}  {'max':>14}  {'mean':>14}  {'guess':<25}")
    print("-" * 130)

    seq = 0
    for off in zoffs:
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) < 1_000_000:
            continue
        # Try f64 first
        n_f64 = len(d) // 8
        arr = np.frombuffer(d[:n_f64*8], dtype="<f8")
        mn, mx, mean = float(arr.min()), float(arr.max()), float(arr.mean())
        # Try f32 as fallback
        n_f32 = len(d) // 4
        arr32 = np.frombuffer(d[:n_f32*4], dtype="<f4")
        mn32, mx32, mean32 = float(arr32.min()), float(arr32.max()), float(arr32.mean())

        # Guess variable
        guess = ""
        if -2 < mn < 0 and 0 < mx < 15 and abs(mean) < 5:
            guess = "PRESSURE? (GPa)"
        elif -1.5e3 < mn < 0 and 0 < mx < 1.5e3:
            guess = "VEL? (m/s)"
        elif 0 <= mn and 0 < mx < 30 and mean > 0:
            guess = "DENSITY? (g/cm3)"
        elif 0 <= mn and mx > 100:
            guess = "TEMP/STRESS?"

        print(f"{seq:>3}  {off:>12,}  {len(d):>12,}  {n_f64:>10,}  {mn:>14.4g}  {mx:>14.4g}  {mean:>14.4g}  {guess}")
        seq += 1
        if seq >= n_to_sample:
            break

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
