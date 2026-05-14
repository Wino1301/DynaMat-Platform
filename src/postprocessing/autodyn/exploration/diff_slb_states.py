"""Read both cycle-0 and cycle-125 .slb files. For every chunk, try f32 AND f64
interpretations and report (a) which interpretation looks numeric, (b) statistics,
(c) per-chunk diff between cycles (to identify state variables).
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


def decode_all(path):
    data = Path(path).read_bytes()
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
    return chunks


def stats(arr, sentinel=1e10):
    mask = np.abs(arr) < sentinel
    sub = arr[mask]
    if len(sub) == 0:
        return None
    return float(sub.min()), float(sub.max()), float(sub.mean()), int(mask.sum())


def best_view(d):
    """Return (dtype_label, array, stats) — pick whichever interp gives non-tiny values."""
    n_f64 = len(d) // 8
    n_f32 = len(d) // 4
    a64 = np.frombuffer(d[:n_f64*8], dtype="<f8")
    a32 = np.frombuffer(d[:n_f32*4], dtype="<f4")
    s64 = stats(a64)
    s32 = stats(a32)
    # Heuristic: if f64 max < 1e-100, it's denormalized garbage -> use f32
    if s64 is not None and abs(s64[1]) < 1e-100 and s32 is not None and abs(s32[1]) > 1e-30:
        return "f32", a32, s32
    return "f64", a64, s64


def main(p0, p125):
    print(f"Loading cycle 0 chunks from: {Path(p0).name}")
    c0 = decode_all(p0)
    print(f"  {len(c0)} big chunks")
    print(f"Loading cycle 125 chunks from: {Path(p125).name}")
    c125 = decode_all(p125)
    print(f"  {len(c125)} big chunks")

    n = max(len(c0), len(c125))
    print(f"\nPer-chunk comparison (showing first {n} or until mismatch):")
    print(f"{'#':>3}  {'sz0':>11}  {'sz125':>11}  {'dt':>4}  {'min0':>11}  {'max0':>11}  {'mean0':>11}  {'min125':>11}  {'max125':>11}  {'mean125':>11}  {'changed':>7}")
    print("-" * 145)

    for i in range(n):
        if i >= len(c0) or i >= len(c125):
            print(f"{i:>3}  -- chunks beyond shorter file --")
            break
        off0, sz0, d0 = c0[i]
        off125, sz125, d125 = c125[i]
        # Same logical chunk?
        # If sizes differ, it's not the same chunk -> report both stats with separate views
        dt0, a0, s0 = best_view(d0)
        dt125, a125, s125 = best_view(d125)
        # Match dtype if possible
        dt = dt125 if dt125 == dt0 else f"{dt0}/{dt125}"
        if s0 is None: s0 = (0,0,0,0)
        if s125 is None: s125 = (0,0,0,0)
        # Changed?
        changed = "YES" if (sz0 == sz125 and abs(s125[1] - s0[1]) > 1e-9) else "no"
        print(f"{i:>3}  {sz0:>11,}  {sz125:>11,}  {dt:>4}  "
              f"{s0[0]:>11.4g}  {s0[1]:>11.4g}  {s0[2]:>11.4g}  "
              f"{s125[0]:>11.4g}  {s125[1]:>11.4g}  {s125[2]:>11.4g}  "
              f"{changed:>7}")

    # Highlight pressure candidates: variables that go from 0 (cycle 0) to a real range (cycle 125)
    print(f"\n=== Variables that became non-zero between cycle 0 and 125 ===")
    print(f"(these are the time-varying state we want)\n")
    for i in range(min(len(c0), len(c125))):
        off0, sz0, d0 = c0[i]
        off125, sz125, d125 = c125[i]
        if sz0 != sz125:
            continue
        dt125, a125, s125 = best_view(d125)
        dt0, a0, s0 = best_view(d0)
        if s0 is None or s125 is None:
            continue
        # Was zero, now non-zero
        if abs(s0[1]) < 1e-6 and abs(s125[1]) > 1e-3:
            n_active = s125[3]
            n_nonzero = int(np.sum((np.abs(a125) < 1e10) & (np.abs(a125) > 1e-12)))
            print(f"  chunk {i}: dtype={dt125}, range [{s125[0]:.4g}, {s125[1]:.4g}], "
                  f"mean {s125[2]:.4g}, active={n_active:,}, nonzero={n_nonzero:,}")
            # Guess
            mn, mx = s125[0], s125[1]
            if -10 <= mn < 0 and 0 < mx < 10:
                print(f"     -> CANDIDATE PRESSURE (GPa): peak {mx:.3g}, min {mn:.3g}")
            elif -1500 < mn < 0 and 0 < mx < 1500:
                print(f"     -> CANDIDATE VELOCITY (m/s): range {mn:.3g} to {mx:.3g}")
            elif 0 < mx < 5000:
                print(f"     -> CANDIDATE TEMP/STRESS (MPa or K): peak {mx:.3g}")
            elif 1e3 < mx < 1e7:
                print(f"     -> CANDIDATE STRESS (kPa) or ENERGY (J/m3): peak {mx:.3g}")
            elif 1e7 < mx:
                print(f"     -> CANDIDATE PRESSURE (Pa): peak {mx:.3g} = {mx/1e9:.3g} GPa")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
