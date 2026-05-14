"""Fast-scan a .ad restart file: probe each zlib offset with a SHORT max output
limit, only fully decompress the chunks whose first stream block confirms a
field-sized payload.
"""
import sys
import zlib
import re
from pathlib import Path
import numpy as np


EUL_CELLS = 260 * 260 * 30   # 2,028,000
EUL_NODES = 261 * 261 * 31   # 2,111,751
EUL_BUFFER = 262 * 262 * 32  # 2,196,608


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def find_var_markers(data):
    pat = re.compile(rb"[A-Z][A-Z0-9. \-]{4,29}\x00")
    out = []
    for m in pat.finditer(data):
        s = m.group()[:-1].decode("ascii", "replace").strip()
        if 5 <= len(s) <= 28 and any(c.isalpha() for c in s):
            out.append((m.start(), s))
    return out


def fast_decompress(data, off, *, soft_cap=8_000_000):
    """Decompress incrementally; abort and return None if first 200 KB look
    bogus, or if total exceeds soft_cap. Returns bytes or None.
    """
    decomp = zlib.decompressobj()
    out = bytearray()
    pos = off
    end = min(len(data), off + 50_000_000)
    chunk_step = 200_000
    try:
        while pos < end:
            piece = decomp.decompress(bytes(memoryview(data)[pos:pos+chunk_step]))
            if not piece and decomp.unused_data:
                break
            out.extend(piece)
            pos += chunk_step
            if decomp.eof:
                break
            if len(out) > soft_cap:
                # Decompress remaining without buffering further? Just break.
                # We have enough to see the size pattern.
                while not decomp.eof and pos < end:
                    piece = decomp.decompress(bytes(memoryview(data)[pos:pos+chunk_step]))
                    if not piece and decomp.unused_data:
                        break
                    out.extend(piece)
                    pos += chunk_step
                break
    except zlib.error:
        return None
    return bytes(out)


def main(path):
    p = Path(path)
    print(f"=== {p.name} ({p.stat().st_size:,} B) ===\n")
    data = p.read_bytes()

    markers = find_var_markers(data)
    interesting = ["PRESSURE", "DENSITY", "X-VEL", "Y-VEL", "Z-VEL",
                   "TEMPERATURE", "MIS.STRESS", "YLD.STRESS", "STRESS",
                   "STRAIN", "ENERGY", "VOLUME", "MASS", "VOID", "MATERIAL",
                   "MAT.LOC", "GEOMETRY", "EFF.STN", "ABS VEL"]
    print(f"=== Variable name markers (filtered) ===")
    for off, txt in markers:
        if any(k in txt for k in interesting):
            print(f"  off={off:>12,}  {txt!r}")

    zoffs = find_zlib(data)
    print(f"\nzlib candidate offsets: {len(zoffs):,}")
    print("Probing... only printing chunks >= 1 MB\n")
    print(f"{'#':>3}  {'offset':>12}  {'decomp':>12}  {'preceding label':<28}  {'min':>12}  {'max':>12}  {'mean':>12}  {'note'}")
    print("-" * 160)

    seen_offsets = set()
    last_progress = 0
    for k, off in enumerate(zoffs):
        if off in seen_offsets:
            continue
        if k - last_progress >= 250:
            print(f"  ...progress {k}/{len(zoffs)}", flush=True)
            last_progress = k
        d = fast_decompress(data, off)
        if d is None or len(d) < 1_000_000:
            continue
        # found a big chunk
        n64 = len(d) // 8
        n32 = len(d) // 4
        # decide dtype
        a64 = np.frombuffer(d[:n64*8], dtype="<f8")
        a32 = np.frombuffer(d[:n32*4], dtype="<f4")
        f64_finite = np.isfinite(a64) & (np.abs(a64) < 1e30)
        f32_finite = np.isfinite(a32) & (np.abs(a32) < 1e30)
        if f64_finite.sum() > 0 and abs(a64[f64_finite]).max() > 1e-30 and len(d) % 8 == 0:
            arr, dt, n = a64, "f64", n64
        else:
            arr, dt, n = a32, "f32", n32
        finite = np.isfinite(arr) & (np.abs(arr) < 1e30)
        sub = arr[finite]
        if len(sub) == 0:
            mn = mx = mean_v = 0.0
        else:
            mn, mx, mean_v = float(sub.min()), float(sub.max()), float(sub.mean())

        label = ""
        for moff, mt in markers:
            if moff < off:
                label = mt
            else:
                break

        note = ""
        for n_target, name in [
            (EUL_BUFFER, "EulBuf"),
            (EUL_NODES, "EulNodes"),
            (EUL_CELLS, "EulCells"),
            (1_000_000, "1M"),
            (4_000_000, "4M"),
        ]:
            if n == n_target:
                note = f"<<< {name} {dt}"
                break

        print(f"{k:>3}  {off:>12,}  {len(d):>12,}  {label:<28}  {mn:>12.4g}  {mx:>12.4g}  {mean_v:>12.4g}  {note}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
