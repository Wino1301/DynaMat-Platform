"""Standalone Autodyn .adres parser - runs as subprocess to avoid kernel crashes.

Usage:
    python parse_adres.py <adres_dir> <output_csv>

Streams every chunk in every cycle file, writes per-chunk stats to CSV.
Memory bounded: never holds more than a few MB at a time.
"""
import sys
import zlib
import gc
import csv
import struct
from pathlib import Path


def find_zlib_offsets(data):
    """Find all 0x789c zlib magic byte locations."""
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
    """Decompress at offset. Returns None on failure. Memory-bounded."""
    try:
        # memoryview avoids a copy for failed attempts
        mv = memoryview(data)[offset:offset + max_input]
        return zlib.decompressobj().decompress(bytes(mv))
    except zlib.error:
        return None


def chunk_min_max_mean(buf):
    """Compute (min, max, mean, nz_frac) on float32 LE buffer without numpy."""
    n = len(buf) // 4
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    floats = struct.unpack(f"<{n}f", buf[:n * 4])
    mn = min(floats)
    mx = max(floats)
    s = sum(floats)
    nz = sum(1 for v in floats if abs(v) > 1e-12)
    return mn, mx, s / n, nz / n


def main(adres_dir: Path, out_csv: Path):
    cycle_files = sorted(
        adres_dir.glob("*_0_*.adres"),
        key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
    )
    if not cycle_files:
        print(f"ERROR: no cycle files in {adres_dir}", file=sys.stderr)
        return 1

    print(f"Output: {out_csv}")
    print(f"Files:  {len(cycle_files)}")
    for p in cycle_files:
        cyc = int(p.stem.rsplit("_", 1)[-1])
        print(f"  cycle {cyc:>4d}: {p.stat().st_size:>12,} bytes")

    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cycle", "chunk_seq", "size_bytes", "n_f32",
                    "min", "max", "mean", "nz_frac"])
        fh.flush()

        total = 0
        for path in cycle_files:
            cycle = int(path.stem.rsplit("_", 1)[-1])
            data = path.read_bytes()
            zoffs = find_zlib_offsets(data)
            seq = 0
            attempts = 0
            for off in zoffs:
                attempts += 1
                decomp = safe_decompress(data, off)
                if decomp is None or len(decomp) < 1000:
                    if decomp is not None:
                        del decomp
                    continue
                try:
                    mn, mx, mean, nz = chunk_min_max_mean(decomp)
                except Exception:
                    mn = mx = mean = nz = float("nan")
                w.writerow([
                    cycle, seq, len(decomp), len(decomp) // 4,
                    f"{mn:.6g}", f"{mx:.6g}", f"{mean:.6g}", f"{nz:.4f}",
                ])
                del decomp
                seq += 1
                total += 1
                if seq % 20 == 0:
                    fh.flush()
                    gc.collect()
            del data
            gc.collect()
            print(f"  cycle {cycle}: {seq} chunks decoded ({attempts} attempts)", flush=True)
        fh.flush()

    print(f"\nDone. {total} chunks total. CSV: {out_csv}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
