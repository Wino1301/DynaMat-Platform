"""Force-interpret all .slb chunks as f32 to find any pressure-scale variable
(peak in [-15, +15] GPa range, suggesting Pa, kPa, MPa, or GPa storage).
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


def main(p125):
    print(f"Loading: {Path(p125).name}")
    data = Path(p125).read_bytes()
    zoffs = find_zlib(data)

    chunks = []
    for off in zoffs:
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
        except zlib.error:
            continue
        if len(d) >= 1_000_000:
            chunks.append((off, len(d), d))
    chunks.sort()
    del data

    print(f"  {len(chunks)} chunks loaded\n")

    print(f"{'#':>3}  {'size':>11}  {'dtype':>6}  {'min':>14}  {'max':>14}  {'mean':>14}  {'nonzero':>10}  {'pressure_check'}")
    print("-" * 130)

    SENT = 1e10
    for i, (off, sz, d) in enumerate(chunks):
        for dtype in ["<f4", "<f8"]:
            n = len(d) // (4 if dtype == "<f4" else 8)
            arr = np.frombuffer(d[:n * (4 if dtype == "<f4" else 8)], dtype=dtype)
            mask = (np.abs(arr) < SENT) & np.isfinite(arr)
            sub = arr[mask]
            if len(sub) == 0:
                continue
            mn, mx, mean = float(sub.min()), float(sub.max()), float(sub.mean())
            nz = int(np.sum(np.abs(sub) > 1e-12))
            # Skip uninteresting all-zero or tiny-denormalized
            if abs(mx) < 1e-30 and abs(mn) < 1e-30:
                continue
            # Skip if values are all NaN/Inf
            if not np.isfinite(mn) or not np.isfinite(mx):
                continue
            # Pressure check: peak in {1e-3 to 1e10}, with a negative tail
            press_check = ""
            if -15 <= mn <= 0 and 1 <= mx <= 15:
                press_check = "<<< MAYBE GPa"
            elif -15e3 <= mn <= 0 and 1e3 <= mx <= 1.5e4:
                press_check = "<<< MAYBE MPa"
            elif -15e9 <= mn <= 0 and 1e9 <= mx <= 1.5e10:
                press_check = "<<< MAYBE Pa"
            elif -1500 <= mn <= 0 and 100 <= mx <= 1500:
                press_check = "(VEL? m/s)"
            elif 0 <= mn and 100 <= mx <= 5000:
                press_check = "(TEMP? K-rise, or stress MPa)"
            print(f"{i:>3}  {sz:>11,}  {dtype:>6}  {mn:>14.4g}  {mx:>14.4g}  {mean:>14.4g}  {nz:>10,}  {press_check}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
