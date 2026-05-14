"""Analyze a binary .ad restart file. Restart files contain the FULL state
(mesh geometry + field data) needed to resume the simulation, so unlike .adres
they should give us the spatial mapping for free.

Strategy:
  1. Inventory all zlib chunks (size + offset).
  2. Look for chunks matching mesh-coord byte counts:
       3 * 261*261*31 * 8 = 50,682,024 B  (Eulerian node xyz f64)
       3 * 261*261*31 * 4 = 25,341,012 B  (Eulerian node xyz f32)
       3 * 101*101*11 * 8 =  2,996,352 B  (Flyer node xyz f64)
       3 * 101*101*11 * 4 =  1,498,176 B  (Flyer node xyz f32)
  3. Look for cell-count fields (Eulerian cells = 260*260*30 = 2,028,000):
       2,028,000 * 4 = 8,112,000 B  (cell-data f32)
       2,028,000 * 8 = 16,224,000 B (cell-data f64)
  4. Search for variable name markers in plain text adjacent to chunks.

Usage: python analyze_ad_restart.py <path_to_.ad> [output_dir]
"""
import sys
import zlib
import struct
import gc
from pathlib import Path
from collections import Counter


EULERIAN_NODES_IJK = (261, 261, 31)
EULERIAN_CELLS_IJK = (260, 260, 30)
FLYER_NODES_IJK    = (101, 101, 11)
FLYER_CELLS_IJK    = (100, 100, 10)


def prod(t):
    p = 1
    for v in t:
        p *= v
    return p


def find_zlib_offsets(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0:
            return out
        out.append(i)
        i += 1


def safe_decompress(data, offset, max_input=8_000_000):
    try:
        mv = memoryview(data)[offset:offset + max_input]
        return zlib.decompressobj().decompress(bytes(mv))
    except zlib.error:
        return None


def find_text_markers(data, min_len=6):
    """Scan for ASCII variable-name markers (uppercase + dot + space-padded).
    Autodyn variables look like 'PRESSURE', 'X-VEL   ', 'MIS.STRESS', etc.
    """
    import re
    markers = []
    pat = re.compile(rb"[A-Z][A-Z0-9. \-]{%d,30}" % (min_len - 1))
    for m in pat.finditer(data):
        s = m.group().rstrip().decode("ascii", "replace")
        if 6 <= len(s) <= 24 and any(c.isalpha() for c in s):
            markers.append((m.start(), s))
    return markers


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    ad_file = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ad_file.parent

    print(f"Analyzing: {ad_file}")
    print(f"  size: {ad_file.stat().st_size:,} bytes\n")

    # Hypothesis sizes
    targets = {
        3 * prod(EULERIAN_NODES_IJK) * 8: "Eulerian node xyz f64",
        3 * prod(EULERIAN_NODES_IJK) * 4: "Eulerian node xyz f32",
        prod(EULERIAN_NODES_IJK) * 8:     "Eulerian nodes scalar f64",
        prod(EULERIAN_NODES_IJK) * 4:     "Eulerian nodes scalar f32",
        prod(EULERIAN_CELLS_IJK) * 8:     "Eulerian cells scalar f64",
        prod(EULERIAN_CELLS_IJK) * 4:     "Eulerian cells scalar f32",
        3 * prod(FLYER_NODES_IJK) * 8:    "Flyer node xyz f64",
        3 * prod(FLYER_NODES_IJK) * 4:    "Flyer node xyz f32",
        prod(FLYER_CELLS_IJK) * 8:        "Flyer cells scalar f64",
        prod(FLYER_CELLS_IJK) * 4:        "Flyer cells scalar f32",
    }
    print("Mesh-size targets to look for:")
    for sz, name in sorted(targets.items()):
        print(f"  {sz:>14,} B  -> {name}")
    print()

    data = ad_file.read_bytes()
    zoffs = find_zlib_offsets(data)
    print(f"zlib magic candidates: {len(zoffs)}")

    # Pass 1: inventory
    chunks = []  # (offset, size)
    sizes = Counter()
    succ = 0
    print("Decompressing all chunks (max_input=8 MB)...")
    for off in zoffs:
        d = safe_decompress(data, off, max_input=8_000_000)
        if d is None or len(d) < 4:
            continue
        chunks.append((off, len(d)))
        sizes[len(d)] += 1
        succ += 1
        if succ % 50 == 0:
            gc.collect()
            print(f"  {succ} decoded...", flush=True)
    gc.collect()
    print(f"\nTotal decoded: {succ} of {len(zoffs)}\n")

    # Print top size classes
    print(f"{'Size (B)':>14}  {'Count':>6}  {'Total':>14}  {'Match':<40}")
    print("-" * 80)
    for sz, count in sorted(sizes.items(), key=lambda kv: -kv[1] * kv[0])[:25]:
        match = ""
        for tsz, name in targets.items():
            if sz == tsz:
                match = f"<<< {name}"
                break
            if sz - 8 == tsz:
                match = f"<<< {name} (+8B header)"
                break
            if sz - 16 == tsz:
                match = f"<<< {name} (+16B header)"
                break
        print(f"{sz:>14,}  {count:>6,}  {sz*count:>14,}  {match}")

    # Pass 2: any chunk matching a target?
    print("\n=== Mesh-size matches ===")
    target_sizes = set(targets.keys())
    target_sizes_h = {sz + 8 for sz in target_sizes} | {sz + 16 for sz in target_sizes}
    matched = []
    for off, sz in chunks:
        if sz in target_sizes:
            matched.append((off, sz, targets[sz], 0))
        elif sz in target_sizes_h:
            for tsz, name in targets.items():
                if sz - 8 == tsz:
                    matched.append((off, sz, name, 8))
                    break
                if sz - 16 == tsz:
                    matched.append((off, sz, name, 16))
                    break
    print(f"Found {len(matched)} chunks matching mesh-size hypotheses:")
    for off, sz, name, hdr in matched[:30]:
        print(f"  offset={off:>12,}  size={sz:>14,}  ({name}, header={hdr}B)")

    # Pass 3: dump first matched node-coord chunk as proof
    for off, sz, name, hdr in matched:
        if "xyz" in name:
            print(f"\n=== Sampling {name} at offset {off:,} ===")
            d = safe_decompress(data, off, max_input=80_000_000)
            if d is None:
                print("  decompression failed")
                continue
            payload = d[hdr:]
            n = 3 * prod(EULERIAN_NODES_IJK) if "Eulerian" in name else 3 * prod(FLYER_NODES_IJK)
            ftype = "<f8" if "f64" in name else "<f4"
            sz_per_v = 8 if "f64" in name else 4
            try:
                vals = struct.unpack(f"<{n}{'d' if 'f64' in name else 'f'}",
                                     payload[:n * sz_per_v])
            except struct.error as e:
                print(f"  unpack failed: {e}")
                continue
            xs = vals[0::3]
            ys = vals[1::3]
            zs = vals[2::3]
            print(f"  X range: {min(xs):.5g} .. {max(xs):.5g}  ({len(xs):,} vals)")
            print(f"  Y range: {min(ys):.5g} .. {max(ys):.5g}")
            print(f"  Z range: {min(zs):.5g} .. {max(zs):.5g}")
            # First 5 coords
            print(f"  First 5 nodes (x,y,z):")
            for k in range(5):
                print(f"    {xs[k]:.6g}, {ys[k]:.6g}, {zs[k]:.6g}")
            # Outpath
            outpath = out_dir / f"{ad_file.stem}_{name.replace(' ', '_')}.bin"
            outpath.write_bytes(payload[:n * sz_per_v])
            print(f"  Saved raw coord buffer: {outpath}")
            break  # Just dump the first xyz match

    # Pass 4: Look for variable name markers near chunks
    print("\n=== Variable name markers (text) ===")
    markers = find_text_markers(data)
    interesting = ["PRESSURE", "X-VEL", "Y-VEL", "Z-VEL", "DENSITY", "MASS",
                   "EnergyInternal", "TEMPERATURE", "STRESS", "STRAIN",
                   "X-COORD", "Y-COORD", "Z-COORD", "VOLUME", "MATERIAL"]
    found_markers = []
    for off, txt in markers:
        for keyword in interesting:
            if keyword in txt or txt in keyword:
                found_markers.append((off, txt))
                break
    print(f"Found {len(found_markers)} interesting markers (showing first 40):")
    for off, txt in found_markers[:40]:
        # Find next zlib chunk after marker
        next_zoff = next((z for z in zoffs if z > off), None)
        gap = next_zoff - off if next_zoff else -1
        print(f"  offset={off:>12,}  '{txt:<24}'  next_zlib=+{gap}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
