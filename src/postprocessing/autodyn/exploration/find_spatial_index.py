"""Look at every record up to the first big-data record. Decompress all zlib
records and report decomp size + value range for each. We are looking for a
record that holds INTEGER VALUES with range up to ~2,000,000 (the Eulerian
cell count) — that would be the spatial index.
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

    pos = 0; idx = 0
    print(f"{'idx':>4}  {'pos':>9}  {'len':>9}  {'kind':<10}  {'decomp':>10}  {'as_i32 stats':<55}  {'note'}")
    print("-" * 160)

    while pos + 8 <= len(data):
        n = struct.unpack(">I", data[pos:pos+4])[0]
        if n == 0 or pos + 8 + n > len(data): break
        body = data[pos+4:pos+4+n]
        if struct.unpack(">I", data[pos+4+n:pos+8+n])[0] != n: break

        kind = "raw"
        decomp = b""
        if body[:2] == b"\x78\x9c":
            try:
                decomp = zlib.decompress(body)
                kind = "zlib"
            except zlib.error:
                pass

        # Always probe BOTH the raw body and the decompressed payload as i32
        for what, blob in [("raw", body), ("decomp", decomp)]:
            if not blob or len(blob) < 16 or len(blob) % 4 != 0:
                continue
            a32 = np.frombuffer(blob, dtype="<i4")
            if a32.size > 100000:  # skip huge probes (those are data records)
                continue
            mn, mx = int(a32.min()), int(a32.max())
            n_unique = min(len(np.unique(a32)), 9999)
            note = ""
            # Look for cell-index-class values (range up to a few million)
            if mx > 1000 and mx < 5_000_000 and mn >= -1:
                note = "<<< CELL_INDEX?"
            # Material IDs (0..10)
            elif 0 <= mn and 0 <= mx <= 10 and n_unique <= 5:
                note = f"<<< matID? ({n_unique} unique)"
            stats = f"min={mn}, max={mx}, n={a32.size}, uniq={n_unique}"
            if note:
                # only print interesting interpretations
                tag = f"as_{what}_i32"
                preview = ""
                if mx > 1000 and mx < 5_000_000:
                    preview = f"  first10: {list(a32[:10])}"
                print(f"  {idx:>4}  {pos:>9,}  {n:>9,}  {kind:<10}  {len(decomp) if decomp else 0:>10,}  {tag:<10} {stats:<45}  {note}{preview}")

        pos += 8 + n
        idx += 1
        if n >= 100_000:
            break  # stop at first big record

    print(f"\nWalked {idx} records up to first big-data block.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
