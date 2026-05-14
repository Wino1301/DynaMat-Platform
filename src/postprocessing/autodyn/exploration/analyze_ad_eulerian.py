"""Find the Eulerian state in an .ad restart file by hunting for the
2,028,000-cell-sized chunks. Works in two passes:

  Pass 1: cheap inventory at 4 MB max_input -> succeeds for small chunks
  Pass 2: For all FAILED offsets, retry with 32 MB max_input -> catches the big ones

Usage: python analyze_ad_eulerian.py <path_to_.ad>
"""
import sys
import zlib
import struct
import gc
from pathlib import Path
from collections import Counter


# Cells = nodes - 1 along each axis, hence 260*260*30
EULERIAN_CELLS = 260 * 260 * 30          # 2,028,000
EULERIAN_NODES = 261 * 261 * 31          # 2,111,751
TOTAL_CELLS    = EULERIAN_CELLS + 100 * 100 * 10  # +flyer = 2,128,000


def find_zlib_offsets(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0:
            return out
        out.append(i)
        i += 1


def safe_decompress(data, offset, max_input):
    try:
        mv = memoryview(data)[offset:offset + max_input]
        return zlib.decompressobj().decompress(bytes(mv))
    except zlib.error:
        return None


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    ad = Path(sys.argv[1])
    print(f"File: {ad}  ({ad.stat().st_size:,} B)")
    data = ad.read_bytes()
    zoffs = find_zlib_offsets(data)
    print(f"zlib magic candidates: {len(zoffs):,}")

    # Pass 1
    print("\nPass 1: max_input = 4 MB...")
    sizes = Counter()
    successes = []
    failures = []
    for k, off in enumerate(zoffs):
        d = safe_decompress(data, off, 4_000_000)
        if d is None or len(d) < 4:
            failures.append(off)
            continue
        sizes[len(d)] += 1
        successes.append((off, len(d)))
        if (k + 1) % 10000 == 0:
            print(f"  scanned {k+1:,} candidates", flush=True)
    gc.collect()
    print(f"  decoded: {len(successes):,}, failed: {len(failures):,}")

    # Pass 2: only on failures, with bigger budget
    print(f"\nPass 2: retry {len(failures):,} failed offsets with max_input = 100 MB...")
    big_chunks = []  # (offset, size)
    for k, off in enumerate(failures):
        d = safe_decompress(data, off, 100_000_000)
        if d is None or len(d) < 1000:
            continue
        sizes[len(d)] += 1
        big_chunks.append((off, len(d)))
        if (k + 1) % 200 == 0:
            print(f"  retried {k+1:,}, recovered {len(big_chunks):,}", flush=True)
            gc.collect()
    gc.collect()
    print(f"  recovered: {len(big_chunks):,}")

    # Show the big ones
    print(f"\n=== Top 20 biggest sizes recovered in pass 2 ===")
    for off, sz in sorted(big_chunks, key=lambda x: -x[1])[:20]:
        n_f32 = sz // 4
        n_f64 = sz // 8
        match = ""
        for n_target, name in [
            (EULERIAN_CELLS, "Eulerian cells"),
            (EULERIAN_NODES, "Eulerian nodes"),
            (TOTAL_CELLS, "Total cells"),
            (3 * EULERIAN_NODES, "3*Eulerian nodes (xyz)"),
        ]:
            if sz == n_target * 4: match = f"{name} f32"
            elif sz == n_target * 8: match = f"{name} f64"
            elif sz - 8 == n_target * 4: match = f"{name} f32+8B"
            elif sz - 8 == n_target * 8: match = f"{name} f64+8B"
        print(f"  off={off:>12,}  size={sz:>12,}  n_f32={n_f32:>10,}  n_f64={n_f64:>10,}  {match}")

    # Top 30 size classes overall
    print(f"\n=== Top 30 size classes (entire file) ===")
    print(f"{'Size (B)':>14}  {'Count':>6}  {'n_f32':>10}  {'n_f64':>10}")
    print("-" * 55)
    for sz, cnt in sorted(sizes.items(), key=lambda kv: -kv[1] * kv[0])[:30]:
        print(f"{sz:>14,}  {cnt:>6,}  {sz//4:>10,}  {sz//8:>10,}")

    # Check explicitly for Eulerian cell f32 (8,112,000 B) and f64 (16,224,000 B)
    print(f"\n=== Looking for {EULERIAN_CELLS:,}-element chunks (Eulerian cell field) ===")
    for tsz, label in [
        (EULERIAN_CELLS * 4, "f32"),
        (EULERIAN_CELLS * 8, "f64"),
        (EULERIAN_CELLS * 4 + 8, "f32+8B"),
        (EULERIAN_CELLS * 8 + 8, "f64+8B"),
        (TOTAL_CELLS * 4, "total f32"),
        (TOTAL_CELLS * 8, "total f64"),
        (EULERIAN_NODES * 4, "node f32"),
        (EULERIAN_NODES * 8, "node f64"),
    ]:
        if tsz in sizes:
            print(f"  size {tsz:,} ({label}): {sizes[tsz]} chunks")

    # Sample one Eulerian-sized chunk if found
    target_eul_f32 = EULERIAN_CELLS * 4
    target_eul_f64 = EULERIAN_CELLS * 8
    print(f"\n=== Sample first Eulerian-sized chunk ===")
    for off, sz in big_chunks + successes:
        if sz in (target_eul_f32, target_eul_f64,
                 target_eul_f32 + 8, target_eul_f64 + 8):
            print(f"\nFound at offset {off:,}, size {sz:,}")
            d = safe_decompress(data, off, 100_000_000)
            if d is None:
                print("  <decompression failed on retry>")
                continue
            ftype = "f64" if sz >= target_eul_f64 else "f32"
            sz_per = 8 if ftype == "f64" else 4
            n = sz // sz_per
            fmt = f"<{n}{'d' if ftype == 'f64' else 'f'}"
            try:
                vals = struct.unpack(fmt, d[:n * sz_per])
            except struct.error:
                # try with header
                vals = struct.unpack(fmt, d[8:8 + n * sz_per])
            mn = min(vals); mx = max(vals)
            mean = sum(vals) / len(vals)
            print(f"  {ftype}: n={n:,}, min={mn:.4g}, max={mx:.4g}, mean={mean:.4g}")
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
