"""3-axis slice viewer for the 1M-cell pressure chunk.
Tries reshape (100,100,100) and slices through all 3 mid-planes in both F and C order.
"""
import sys, zlib, gc
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_zlib_offsets(data):
    out, i = [], 0
    while True:
        i = data.find(b"\x78\x9c", i)
        if i < 0: return out
        out.append(i); i += 1


def main(adres_file, chunk_seq=26, out_path=None):
    adres_file = Path(adres_file)
    if out_path is None:
        out_path = adres_file.parent / f"PRESSURE_3slices_chunk{chunk_seq}.png"
    out_path = Path(out_path)

    data = adres_file.read_bytes()
    target = None; seq = 0
    for off in find_zlib_offsets(data):
        try:
            d = zlib.decompressobj().decompress(memoryview(data)[off:off+3_000_000])
        except zlib.error:
            continue
        if d and len(d) >= 1000:
            if seq == chunk_seq:
                target = d
                print(f"Got chunk_seq={seq} at offset {off}, size {len(d):,} bytes")
                break
            seq += 1
            del d
    del data; gc.collect()
    if target is None:
        print(f"chunk_seq={chunk_seq} not found"); return 1

    arr = np.frombuffer(target, dtype="<f4")
    print(f"Array length: {len(arr):,}, min={arr.min():.4g}, max={arr.max():.4g}, mean={arr.mean():.4g}")

    # 100x100x100 reshape
    NX = NY = NZ = 100
    if len(arr) != NX * NY * NZ:
        print(f"length {len(arr)} != {NX*NY*NZ}"); return 1

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for row, order in enumerate(("F", "C")):
        cube = arr.reshape((NX, NY, NZ), order=order)
        # Three mid-plane slices
        slices = [
            ("mid-i (Y-Z plane)", cube[NX // 2, :, :]),
            ("mid-j (X-Z plane)", cube[:, NY // 2, :]),
            ("mid-k (X-Y plane)", cube[:, :, NZ // 2]),
        ]
        for col, (title, slc) in enumerate(slices):
            ax = axes[row, col]
            im = ax.imshow(slc.T, origin="lower", cmap="hot", aspect="auto")
            ax.set_title(f"{title} (order={order!r})")
            plt.colorbar(im, ax=ax, fraction=0.046, label="GPa")
        del cube
    plt.suptitle(f"PRESSURE candidate, chunk_seq={chunk_seq}, "
                 f"reshape (100,100,100). max={arr.max():.3f} GPa, min={arr.min():.3f} GPa")
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 26,
                  sys.argv[3] if len(sys.argv) > 3 else None))
