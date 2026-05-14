"""Standalone pressure visualizer - runs as subprocess to avoid kernel crashes.

Usage:
    python viz_pressure.py <cycle_file.adres> [--chunk-seq 26] [--shape 100,100,100]

Walks zlib chunks, takes the Nth successful decompression, reshapes, plots a
mid-z slice with proper colorbar in GPa.
"""
import sys
import zlib
import argparse
import struct
import gc
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adres_file", type=Path)
    ap.add_argument("--chunk-seq", type=int, default=26,
                    help="0-based index of successful decompression (default 26 = PRESSURE)")
    ap.add_argument("--expected-size", type=int, default=4_000_000,
                    help="Expected decompressed size in bytes (default 4,000,000 for pressure)")
    ap.add_argument("--shape", type=str, default="100,100,100",
                    help="Reshape dims as nx,ny,nz (must product = number of f32). "
                         "Try 100,100,100  or  200,100,50  or  500,100,20 etc.")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.out is None:
        args.out = args.adres_file.parent / f"PRESSURE_{args.adres_file.stem}_chunk{args.chunk_seq}.png"

    nx, ny, nz = [int(x) for x in args.shape.split(",")]
    target_n = nx * ny * nz

    print(f"File:        {args.adres_file.name}")
    print(f"Chunk seq:   {args.chunk_seq} (expected size {args.expected_size:,} bytes)")
    print(f"Shape:       {nx} x {ny} x {nz} = {target_n:,} cells")

    data = args.adres_file.read_bytes()
    zoffs = find_zlib_offsets(data)
    print(f"File bytes:  {len(data):,}, zlib candidates: {len(zoffs)}")

    target = None
    seq = 0
    for off in zoffs:
        decomp = safe_decompress(data, off)
        if decomp is None or len(decomp) < 1000:
            if decomp is not None:
                del decomp
            continue
        if seq == args.chunk_seq:
            print(f"  -> got chunk_seq={seq} at file offset {off}, size {len(decomp):,} bytes")
            if len(decomp) != args.expected_size:
                print(f"     WARNING: size mismatch (expected {args.expected_size:,})")
            target = decomp
            break
        del decomp
        seq += 1

    del data
    gc.collect()

    if target is None:
        print(f"ERROR: only found {seq} chunks, need at least {args.chunk_seq + 1}")
        return 1

    # Convert to numpy float32 (no header for the 4,000,000-byte class)
    arr = np.frombuffer(target, dtype="<f4")
    print(f"\nField stats:")
    print(f"  n cells: {len(arr):,}")
    print(f"  min:     {arr.min():.4g} GPa")
    print(f"  max:     {arr.max():.4g} GPa")
    print(f"  mean:    {arr.mean():.4g} GPa")
    print(f"  nonzero: {(np.abs(arr) > 1e-12).sum():,} cells "
          f"({(np.abs(arr) > 1e-12).mean():.2%})")

    if len(arr) != target_n:
        print(f"\nERROR: array length {len(arr):,} != shape product {target_n:,}")
        print(f"       Try a different --shape. Common factorizations of {len(arr):,}:")
        for div in (100, 200, 250, 500, 1000):
            if len(arr) % div == 0:
                rem = len(arr) // div
                print(f"         {div} x ? x ? where ?*? = {rem:,}")
        return 1

    # Reshape and plot - try Fortran order first
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, order in zip(axes, ("F", "C")):
        cube = arr.reshape((nx, ny, nz), order=order)
        slc = cube[:, :, nz // 2]
        im = ax.imshow(slc.T, origin="lower", cmap="hot", aspect="equal")
        ax.set_xlabel(f"i (X cells, 0..{nx})")
        ax.set_ylabel(f"j (Y cells, 0..{ny})")
        ax.set_title(f"PRESSURE - mid-z slice (reshape order={order!r})")
        plt.colorbar(im, ax=ax, fraction=0.046, label="Pressure (GPa)")
        del cube, slc

    plt.suptitle(f"{args.adres_file.name} | chunk_seq={args.chunk_seq} | "
                 f"min={arr.min():.3f}, max={arr.max():.3f} GPa")
    plt.tight_layout()
    plt.savefig(args.out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
