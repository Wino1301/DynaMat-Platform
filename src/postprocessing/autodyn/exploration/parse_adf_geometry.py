"""Crack open the GEOMETRY block at the top of an .adf file.

Hypothesis: the small zlib chunks under the GEOMETRY label hold mesh extents
(origin, spacing, dims) so .adf is self-describing.

Strategy:
  1. Locate every ASCII label and zlib offset in the first 8 KB.
  2. Decompress every chunk; report decompressed size and try every plausible
     dtype/struct interpretation against known-truth values:
        - dims  (NI=261, NJ=261, NK=31)        - i32
        - origin (-6.5, -6.5, -0.1) mm          - f32 or f64
        - spacing (0.05, 0.05, 0.05) mm         - f32 or f64
        - extent max (+6.5, +6.5, +1.4) mm      - f32 or f64

Usage:
  python parse_adf_geometry.py <file.adf>
"""
import sys
import zlib
import struct
from pathlib import Path


KNOWN_INTS = {261, 31, 260, 30, 101, 11, 100, 10, 2111751, 2028000, 2}
KNOWN_FLOATS = (-6.5, 6.5, -0.1, 1.4, 0.05, 0.025)


def find_zlib(data: bytes, start: int = 0, end: int | None = None) -> list[int]:
    out, i = [], start
    end = len(data) if end is None else end
    while i < end:
        i = data.find(b"\x78\x9c", i, end)
        if i < 0:
            return out
        out.append(i)
        i += 1


def find_ascii_labels(data: bytes, end: int) -> list[tuple[int, str]]:
    """ASCII labels of length 4-30 within [0, end), composed of A-Z 0-9 . - space."""
    out = []
    i = 0
    while i < end:
        c = data[i]
        if 65 <= c <= 90:  # A-Z
            j = i
            while j < end:
                d = data[j]
                if not (65 <= d <= 90 or 48 <= d <= 57 or d in (32, 45, 46)):
                    break
                j += 1
            s = data[i:j].decode("ascii", "replace").strip()
            if 4 <= len(s) <= 30 and any(ch.isalpha() for ch in s):
                out.append((i, s))
            i = j + 1
        else:
            i += 1
    return out


def hexdump(data: bytes, header: str = "") -> None:
    if header:
        print(f"  {header}")
    for i in range(0, min(len(data), 256), 16):
        chunk = data[i:i+16]
        hex_part = " ".join(f"{b:02x}" for b in chunk)
        ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        print(f"    {i:>4}: {hex_part:<48}  |{ascii_part}|")


def try_interpretations(d: bytes, label: str = "") -> None:
    """Try several dtype interpretations and look for known mesh values."""
    n = len(d)
    print(f"\n  {label} ({n} B)")
    hexdump(d)

    # Try f64 and f32 arrays
    for dtype, name, sz in [("<f8", "f64", 8), ("<f4", "f32", 4), ("<i4", "i32", 4), ("<i8", "i64", 8)]:
        if n % sz != 0:
            continue
        cnt = n // sz
        if cnt == 0 or cnt > 200:
            continue
        try:
            vals = struct.unpack(f"<{cnt}{ {'<f8':'d', '<f4':'f', '<i4':'i', '<i8':'q'}[dtype] }", d[:cnt*sz])
        except struct.error:
            continue
        # Check for matches
        if dtype.startswith("<i"):
            hits = [v for v in vals if v in KNOWN_INTS]
        else:
            hits = [v for v in vals if any(abs(v - kf) < 1e-4 for kf in KNOWN_FLOATS)]
        if hits or cnt <= 30:
            print(f"    {name:<3} ({cnt:>4} vals) hits={hits}")
            print(f"      values: {[round(v, 6) if isinstance(v, float) else v for v in vals[:30]]}")
            if cnt > 30:
                print(f"      ...{cnt-30} more")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    path = Path(argv[1])
    print(f"=== {path.name} ({path.stat().st_size:,} B) ===\n")
    data = path.read_bytes()

    # Look at header bytes (first few KB) before PRESSURE
    pres_idx = data.find(b"PRESSURE")
    print(f"PRESSURE label at offset: {pres_idx:,}")
    head_end = pres_idx if pres_idx > 0 else 8192
    print(f"Header region: 0 .. {head_end:,}")

    # Raw header dump
    print(f"\n=== Raw header (first 256 B) ===")
    hexdump(data[:256])

    # Labels in header
    labels = find_ascii_labels(data, head_end)
    print(f"\n=== ASCII labels in header ===")
    for off, txt in labels:
        print(f"  off={off:>6,}  {txt!r}")

    # zlib offsets in header
    zoffs = find_zlib(data, 0, head_end + 16)
    print(f"\n=== zlib offsets in header: {zoffs} ===")

    # Decompress each header chunk
    for off in zoffs:
        try:
            d = zlib.decompressobj().decompress(bytes(memoryview(data)[off:off + 100_000]))
        except zlib.error as e:
            print(f"\n  offset {off}: zlib error {e}")
            continue
        nearest = ""
        for lo, lt in labels:
            if lo < off:
                nearest = lt
            else:
                break
        try_interpretations(d, label=f"chunk@{off} (after label '{nearest}')")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
