"""Standalone _ad_base analyzer. Inventories all 1755 zlib chunks, groups by size,
looks for mesh geometry data and cell-index mappings.

Usage: python analyze_ad_base.py <path_to_ad_base> [output_dir]
"""
import sys
import zlib
import csv
import gc
import struct
from pathlib import Path
from collections import Counter, defaultdict


def find_zlib_offsets(data):
    offsets = []
    i = 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0:
            break
        offsets.append(i)
        i += 1
    return offsets


def safe_decompress(data, offset, max_input=3_000_000):
    try:
        mv = memoryview(data)[offset:offset + max_input]
        return zlib.decompressobj().decompress(bytes(mv))
    except zlib.error:
        return None


def stats_for(buf, dtype="<f4"):
    n = len(buf) // (4 if "4" in dtype else 8)
    if n == 0:
        return None
    fmt = f"<{n}f" if dtype == "<f4" else f"<{n}d" if dtype == "<f8" else f"<{n}i"
    try:
        vals = struct.unpack(fmt, buf[:n * (4 if "4" in dtype else 8)])
    except struct.error:
        return None
    mn = min(vals); mx = max(vals)
    s = sum(vals); mean = s / n
    return mn, mx, mean, n


def main():
    if len(sys.argv) < 2:
        print(__doc__); return 1
    ad_base = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ad_base.parent

    print(f"Analyzing: {ad_base}")
    print(f"Output to: {out_dir}\n")

    data = ad_base.read_bytes()
    print(f"File size: {len(data):,} bytes")
    zoffs = find_zlib_offsets(data)
    print(f"zlib magic hits: {len(zoffs)}\n")

    # Pass 1: decompress all and tally sizes
    chunk_summary = []  # (offset, decomp_size)
    size_counter = Counter()
    n_attempts = 0
    n_success = 0

    print("Decompressing all chunks (pass 1: inventory)...")
    for off in zoffs:
        n_attempts += 1
        decomp = safe_decompress(data, off)
        if decomp is None or len(decomp) < 4:
            if decomp is not None:
                del decomp
            continue
        size_counter[len(decomp)] += 1
        chunk_summary.append((off, len(decomp)))
        del decomp
        n_success += 1
        if n_success % 100 == 0:
            gc.collect()
            print(f"  {n_success} decoded so far...", flush=True)
    gc.collect()
    print(f"\nDecoded {n_success} of {n_attempts} candidates\n")

    # Print size distribution
    print(f"{'Size (bytes)':>14}  {'n_f32':>10}  {'n_f64':>10}  {'Count':>6}  {'Total':>14}")
    print("-" * 70)
    sorted_sizes = sorted(size_counter.items(), key=lambda kv: -kv[1])
    for sz, count in sorted_sizes[:30]:
        print(f"{sz:>14,}  {sz//4:>10,}  {sz//8:>10,}  {count:>6,}  {sz*count:>14,}")
    total_bytes = sum(sz*c for sz,c in size_counter.items())
    print(f"  ... total decompressed: {total_bytes:,} bytes\n")

    # Pass 2: dump representative chunks of each common size, to inspect
    print("=" * 70)
    print("Sampling each size class (pass 2: content inspection)")
    print("=" * 70)

    samples = {}  # size -> first decompressed buffer
    for off, sz in chunk_summary:
        if sz in samples:
            continue
        decomp = safe_decompress(data, off)
        if decomp:
            samples[sz] = (off, decomp)
        if len(samples) >= 10:  # cap inspection to top size classes
            break

    # Get the most frequent / interesting sizes for sampling (not just the first 10)
    INTERESTING_SIZES = [sz for sz, _ in sorted_sizes[:15]]
    samples = {}
    seen = set()
    for off, sz in chunk_summary:
        if sz in seen or sz not in INTERESTING_SIZES:
            continue
        decomp = safe_decompress(data, off)
        if decomp:
            samples[sz] = (off, decomp)
            seen.add(sz)

    # Mesh hypotheses:
    EULERIAN_CELLS = 261 * 261 * 31  # 2,111,751
    EULERIAN_NODES = 262 * 262 * 32  # 2,196,608
    FLYER_CELLS = 101 * 101 * 11      # 112,211
    FLYER_NODES = 102 * 102 * 12      # 124,848

    print(f"\nKey mesh sizes:")
    print(f"  Eulerian cells: {EULERIAN_CELLS:,}  (3*nodes f64 = {3*EULERIAN_NODES*8:,} B)")
    print(f"  Eulerian nodes: {EULERIAN_NODES:,}  (3*nodes f64 = {3*EULERIAN_NODES*8:,} B)")
    print(f"  Flyer cells:    {FLYER_CELLS:,}    (3*nodes f64 = {3*FLYER_NODES*8:,} B)")
    print(f"  Flyer nodes:    {FLYER_NODES:,}    (3*nodes f64 = {3*FLYER_NODES*8:,} B)")
    print(f"  Origin+spacing+dim grid info: typically 9-72 bytes\n")

    # Inspect each sampled chunk
    for sz in sorted(samples.keys(), reverse=True):
        off, decomp = samples[sz]
        n_f32 = sz // 4
        n_f64 = sz // 8
        n_i32 = sz // 4
        print(f"\n--- Size {sz:,} bytes (n_f32={n_f32:,}, n_f64={n_f64:,}, count={size_counter[sz]}) ---")
        print(f"  Sample at file offset {off}")

        # Match against mesh sizes
        for n_target, name in [
            (3 * EULERIAN_NODES, "3 * Eulerian nodes (xyz coords f64)"),
            (3 * FLYER_NODES, "3 * Flyer nodes (xyz coords f64)"),
            (EULERIAN_NODES, "Eulerian nodes (single field f32)"),
            (EULERIAN_CELLS, "Eulerian cells (cell-data f32)"),
            (FLYER_NODES, "Flyer nodes (f32)"),
            (FLYER_CELLS, "Flyer cells (f32)"),
            (1_000_000, "1M (= active cells fraction?)"),
        ]:
            for typ, sz_per_v in [("f32", 4), ("f64", 8), ("i32", 4)]:
                if sz == n_target * sz_per_v:
                    print(f"  >>> MATCH: {name} as {typ} ({n_target:,} values)")
                if sz - 8 == n_target * sz_per_v:  # with header
                    print(f"  >>> MATCH (8-byte header): {name} as {typ}")

        # Print first values in multiple interpretations
        if sz >= 32:
            print(f"  First bytes (hex): {decomp[:32].hex(' ', 4)}")
            try:
                f64 = struct.unpack("<4d", decomp[:32])
                print(f"  As f64 LE: {[f'{v:.6g}' for v in f64]}")
            except: pass
            try:
                f32 = struct.unpack("<8f", decomp[:32])
                print(f"  As f32 LE: {[f'{v:.6g}' for v in f32]}")
            except: pass
            try:
                i32 = struct.unpack("<8i", decomp[:32])
                print(f"  As i32 LE: {i32}")
            except: pass

        # If chunk size matches a mesh-coordinate hypothesis, save it for further use
        if sz == 3 * EULERIAN_NODES * 8:
            outpath = out_dir / "eulerian_node_coords_f64.bin"
            outpath.write_bytes(decomp)
            print(f"  >>> Saved coordinates to: {outpath}")

        # Special handling: 1M-element chunks (likely cell-data or index arrays)
        if n_f32 == 1_000_000:
            stats = stats_for(decomp, "<f4")
            if stats:
                mn, mx, mean, n = stats
                print(f"  Stats as f32: min={mn:.4g}, max={mx:.4g}, mean={mean:.4g}")
            stats_i = stats_for(decomp, "<i4")
            if stats_i:
                mn, mx, mean, n = stats_i
                print(f"  Stats as i32: min={mn}, max={mx}, mean={mean:.4g}")
                # Cell index arrays would have integer values 0..N
                if 0 <= mn and mx < EULERIAN_CELLS * 2:
                    print(f"  >>> POSSIBLE CELL INDEX ARRAY (max < 2 * Eulerian cells)")

    # Pass 3: write CSV of all chunks for reference
    csv_path = out_dir / "ad_base_chunks.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["offset", "size_bytes", "n_f32"])
        for off, sz in chunk_summary:
            w.writerow([off, sz, sz // 4])
    print(f"\nCSV of all {len(chunk_summary)} chunks written to: {csv_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
