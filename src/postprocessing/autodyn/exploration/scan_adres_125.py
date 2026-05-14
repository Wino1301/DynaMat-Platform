"""Scan the cycle-125 .adres file for AME chunks and compare to .ad findings."""
import struct
import zlib
from pathlib import Path
import numpy as np

SENTINEL_THRESHOLD = 1e10


def find_zlib(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def decode_record_block(data: bytes) -> list[bytes]:
    """Walk records, decompress big ones (>= 50KB)."""
    pos = 0
    out: list[bytes] = []
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos+4])[0]
        if n == 0 or pos + 8 + n > len(data):
            break
        body = data[pos+4:pos+4+n]
        if struct.unpack(">I", data[pos+4+n:pos+8+n])[0] != n:
            break
        if n >= 50_000 and body[:2] == b"\x78\x9c":
            try:
                d = zlib.decompress(body)
            except zlib.error:
                d = None
            if d is not None and len(d) % 8 == 0:
                out.append(d)
        pos += 8 + n
    return out


def main(path):
    p = Path(path)
    print(f"=== {p.name}  ({p.stat().st_size:,} B) ===")
    data = p.read_bytes()

    # Try FORTRAN record decoding first
    rec_chunks = decode_record_block(data)
    print(f"\nFORTRAN records yielded: {len(rec_chunks)} big f64 chunks")

    if rec_chunks:
        n_f64_count: dict[int, int] = {}
        for d in rec_chunks:
            n_f64 = len(d) // 8
            n_f64_count[n_f64] = n_f64_count.get(n_f64, 0) + 1
        print("Decompressed n_f64 histogram:")
        for n_f64 in sorted(n_f64_count.keys(), reverse=True)[:10]:
            print(f"  n_f64={n_f64:>10,}  count={n_f64_count[n_f64]}")

        # Look at first few chunks for coord-like patterns
        print("\nFirst 30 chunk stats:")
        print(f"{'idx':>4}  {'n_f64':>8}  {'sent_pct':>9}  {'min':>11}  {'max':>11}")
        for i, d in enumerate(rec_chunks[:30]):
            arr = np.frombuffer(d, dtype="<f8")
            sent = np.abs(arr) > SENTINEL_THRESHOLD
            sub = arr[~sent & np.isfinite(arr)]
            if len(sub):
                mn, mx = float(sub.min()), float(sub.max())
            else:
                mn = mx = 0.0
            print(f"  {i:>4}  {len(arr):>8,}  {100*sent.mean():>8.1f}%  {mn:>11.4g}  {mx:>11.4g}")
    else:
        # Fall back to flat-zlib (like .adres in old explorations)
        zoffs = find_zlib(data)
        print(f"\nNo FORTRAN records; falling back to flat zlib search ({len(zoffs)} candidates)")
        flat_chunks = []
        for off in zoffs:
            try:
                d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off+10_000_000]))
            except zlib.error:
                continue
            if len(d) >= 100_000:
                flat_chunks.append((off, d))
        flat_chunks.sort()
        print(f"Got {len(flat_chunks)} large flat chunks")
        for i, (off, d) in enumerate(flat_chunks[:20]):
            n_f64 = len(d) // 8
            n_f32 = len(d) // 4
            arr64 = np.frombuffer(d[:n_f64*8], dtype="<f8")
            arr32 = np.frombuffer(d[:n_f32*4], dtype="<f4")
            f64f = np.isfinite(arr64) & (np.abs(arr64) < 1e30)
            f32f = np.isfinite(arr32) & (np.abs(arr32) < 1e30)
            if f64f.sum() > f32f.sum():
                arr, dt = arr64, "f64"
                n = n_f64
            else:
                arr, dt = arr32, "f32"
                n = n_f32
            sub = arr[(np.abs(arr) < 1e10) & np.isfinite(arr)]
            if sub.size:
                mn, mx, mean_v = float(sub.min()), float(sub.max()), float(sub.mean())
            else:
                mn = mx = mean_v = 0.0
            print(f"  off={off:>10,}  decomp={len(d):>10,}  n_{dt}={n:>10,}  range=[{mn:.4g}, {mx:.4g}]  mean={mean_v:.4g}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1]))
