"""Parse Autodyn .ad restart file as a sequence of FORTRAN unformatted records.

Each record is laid out as:
  [4-byte big-endian length N][N bytes of content][4-byte big-endian length N]

The content can be: small int/string headers, or a zlib-compressed payload.
We list every record, flag the large ones, and decode any that look like
field-sized payloads.
"""
import sys
import zlib
import struct
from pathlib import Path
import numpy as np

EUL_BUFFER = 262 * 262 * 32  # 2,196,608


def main(path):
    p = Path(path)
    print(f"=== {p.name} ({p.stat().st_size:,} B) ===\n")
    data = p.read_bytes()

    pos = 0
    record_idx = 0
    big_records = []
    print(f"{'#':>5}  {'pos':>12}  {'len':>10}  {'first 16 bytes':<48}  {'note'}")
    print("-" * 130)
    while pos + 8 <= len(data):
        # Read leading 4-byte big-endian length
        n = struct.unpack(">I", data[pos:pos+4])[0]
        if n == 0 or pos + 4 + n + 4 > len(data):
            print(f"  {record_idx:>5}  pos={pos:,}  invalid n={n} -> aborting record parse")
            break
        body = data[pos+4:pos+4+n]
        trailer_n = struct.unpack(">I", data[pos+4+n:pos+8+n])[0]
        if trailer_n != n:
            print(f"  {record_idx:>5}  pos={pos:,}  HEAD/TAIL mismatch ({n} vs {trailer_n}) -> aborting")
            break
        first16 = body[:16].hex(" ")
        note = ""
        if n >= 100_000:
            big_records.append((record_idx, pos, n, body))
            note = "<<< BIG"
        # Print first 50 records and any big record
        if record_idx < 50 or n >= 100_000:
            preview = first16 + ("..." if n > 16 else "")
            print(f"  {record_idx:>5}  {pos:>12,}  {n:>10,}  {preview:<48}  {note}")
        pos += 4 + n + 4
        record_idx += 1
        if record_idx > 50_000:
            break

    print(f"\nTotal records parsed: {record_idx}")
    print(f"Big records (>=100 KB): {len(big_records)}")

    # Decode big records as zlib
    print(f"\n=== Big records (decompressed) ===")
    print(f"{'#':>5}  {'pos':>12}  {'comp':>10}  {'decomp':>11}  {'dtype':>6}  {'min':>12}  {'max':>12}  {'mean':>12}")
    print("-" * 100)
    for idx, pos, n, body in big_records:
        try:
            d = zlib.decompress(body)
        except zlib.error as e:
            print(f"  {idx:>5}  {pos:>12,}  {n:>10,}  zlib error: {e}")
            continue
        # Decide dtype
        n64 = len(d) // 8
        n32 = len(d) // 4
        a64 = np.frombuffer(d[:n64*8], dtype="<f8")
        a32 = np.frombuffer(d[:n32*4], dtype="<f4")
        f64_finite = np.isfinite(a64) & (np.abs(a64) < 1e30)
        f32_finite = np.isfinite(a32) & (np.abs(a32) < 1e30)
        dt, arr = ("f64", a64) if f64_finite.sum() > f32_finite.sum() else ("f32", a32)
        sub = arr[np.isfinite(arr) & (np.abs(arr) < 1e30)]
        if sub.size:
            mn, mx, mean_v = float(sub.min()), float(sub.max()), float(sub.mean())
        else:
            mn = mx = mean_v = 0.0
        size_tag = ""
        if dt == "f64" and n64 == EUL_BUFFER:
            size_tag = "<<< EulBuf f64"
        elif dt == "f32" and n32 == EUL_BUFFER:
            size_tag = "<<< EulBuf f32"
        elif dt == "f32" and n32 == 1_000_000:
            size_tag = "<<< 1M f32"
        elif dt == "f32" and n32 == 4_000_000:
            size_tag = "<<< 4M f32"
        print(f"  {idx:>5}  {pos:>12,}  {n:>10,}  {len(d):>11,}  {dt:>6}  {mn:>12.4g}  {mx:>12.4g}  {mean_v:>12.4g}  {size_tag}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
