"""Decompress the small records preceding the big-data block in a .ad file
and try every plausible interpretation (i32, i64, f64, u8 mask) to identify
the AME spatial index.

Hypothesis: each Eulerian "chunk" of 100,000 f64 values has a corresponding
index table that maps chunk_position -> (i, j, k) cell, OR a mask telling
which AME cells are filled in this chunk.
"""
import sys
import struct
import zlib
from pathlib import Path
import numpy as np


def main(path):
    p = Path(path)
    print(f"=== {p.name} ===\n")
    data = p.read_bytes()

    # Walk records up to first big record
    pos = 0; idx = 0
    records = []
    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos+4])[0]
        if n == 0 or pos + 8 + n > len(data): break
        body = data[pos+4:pos+4+n]
        if struct.unpack(">I", data[pos+4+n:pos+8+n])[0] != n: break
        records.append((idx, pos, n, body))
        pos += 8 + n
        idx += 1
        # Stop after the first big record
        if n >= 100_000:
            break

    print(f"Walked {idx} records up to first big chunk.\n")

    # Look at the last 30 records (just before the big data block) carefully
    print("=== Last 30 records before first big chunk ===\n")
    for r_idx, r_pos, r_n, r_body in records[-30:]:
        head = r_body[:8].hex(" ") if len(r_body) >= 8 else r_body.hex(" ")
        # Decompress if it looks like zlib
        decomp = None
        if r_body[:2] == b"\x78\x9c":
            try:
                decomp = zlib.decompress(r_body)
            except Exception:
                pass
        info = ""
        if decomp:
            n_d = len(decomp)
            info = f"  -> decomp={n_d:,}"
            if n_d % 4 == 0 and n_d > 100:
                a32 = np.frombuffer(decomp, dtype="<i4")
                if a32.size and a32.min() >= -1 and a32.max() < 1_000_000:
                    info += f"  i32: min={int(a32.min())}, max={int(a32.max())}, n_nonzero={int((a32 != 0).sum()):,}, unique_vals={len(np.unique(a32[:1000]))}"
            if decomp[:8] == b"\x00" * 8 and n_d <= 8 * 200_000:
                # Likely zeros
                pass
        print(f"  rec #{r_idx:>4} pos={r_pos:>9,} len={r_n:>7,}  head={head}{info}")

    # Now decompress key index-candidate records and dump small portions
    print("\n=== Detailed dump of a few candidate index records ===\n")
    # Pick records with body sized 100-2000 bytes that decompress to >50k bytes
    candidates = []
    for r_idx, r_pos, r_n, r_body in records:
        if 100 < r_n < 5000 and r_body[:2] == b"\x78\x9c":
            try:
                d = zlib.decompress(r_body)
                if len(d) >= 50_000:
                    candidates.append((r_idx, r_pos, r_n, len(d), d))
            except Exception:
                pass
    print(f"Candidates: {len(candidates)} records compress >50kB output\n")

    for r_idx, r_pos, r_n, n_d, d in candidates[:10]:
        print(f"  rec #{r_idx} pos={r_pos:,} comp={r_n} -> decomp={n_d:,}")
        # Try i32
        if n_d % 4 == 0:
            a32 = np.frombuffer(d, dtype="<i4")
            print(f"    as i32 ({a32.size:,} vals): min={int(a32.min())}, max={int(a32.max())}, unique<{50}: {len(np.unique(a32))<50}")
            # Show first 30 values
            print(f"      first 30: {list(a32[:30])}")
            print(f"      n_nonzero: {int((a32 != 0).sum()):,}")
            print(f"      unique top-10: {sorted(np.unique(a32))[:10]}")
        # Try f64
        if n_d % 8 == 0:
            a64 = np.frombuffer(d, dtype="<f8")
            finite = np.isfinite(a64) & (np.abs(a64) < 1e30)
            print(f"    as f64 ({a64.size:,} vals): min={a64[finite].min() if finite.any() else 'all-sentinel':.4g}, max={a64[finite].max() if finite.any() else '-':.4g}, sentinel%={100*(~finite).mean():.1f}")
            print(f"      first 10 raw: {list(a64[:10])}")
        # Try u8
        u8 = np.frombuffer(d, dtype=np.uint8)
        u8_unique = np.unique(u8)
        print(f"    as u8 ({u8.size:,} vals): unique={len(u8_unique)}, top-5: {list(u8_unique[:5])}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
