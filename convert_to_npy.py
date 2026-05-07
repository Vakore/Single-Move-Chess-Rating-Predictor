"""
convert_to_npy.py
-----------------
One-time conversion from the compressed HDF5 dataset to flat .npy files
that can be memory-mapped during training.

Boards are stored as uint8 (values are 0/1, so no precision lost) which
cuts board storage from ~40 GB to ~10 GB.  Scalar arrays are tiny and
stored as float32 / int8 as before.

Output files in data/npy/:
    board_a.npy     uint8   (N, 12, 8, 8)
    board_b.npy     uint8   (N, 12, 8, 8)
    scalars.npy     float32 (N, 12)   [turn, move_num, cast×4, qa, sa, ia, qb, sb, ib]
    labels.npy      int8    (N,)

Usage:
    python convert_to_npy.py
    python convert_to_npy.py --h5 data/dataset.h5 --out data/npy
"""

import argparse
import os
import numpy as np
import h5py
from pathlib import Path


def convert(h5_path: str, out_dir: str, chunk: int = 65_536):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Opening {h5_path} …")
    with h5py.File(h5_path, "r") as f:
        N = f["turn"].shape[0]
        print(f"  {N:,} samples")

        # ── Read small arrays fully into RAM (total ~300 MB) ──────────
        print("  Loading scalars …", flush=True)
        turn     = f["turn"][:]           # int8   (N,)
        move_num = f["move_number"][:]    # f32    (N,)
        castling = f["castling"][:]       # f32    (N,4)
        qa = f["qa"][:] / 500.0          # normalise now
        sa = f["sa"][:]
        ia = f["ia"][:]
        qb = f["qb"][:] / 500.0
        sb = f["sb"][:]
        ib = f["ib"][:]
        labels   = f["rating_class"][:]  # int8   (N,)

        scalars = np.stack([
            turn.astype(np.float32),
            move_num,
            castling[:, 0], castling[:, 1],
            castling[:, 2], castling[:, 3],
            qa, sa, ia, qb, sb, ib,
        ], axis=1).astype(np.float32)    # (N, 12)

        print("  Saving scalars.npy …", flush=True)
        np.save(out / "scalars.npy", scalars)
        print("  Saving labels.npy  …", flush=True)
        np.save(out / "labels.npy",  labels)
        del turn, move_num, castling, qa, sa, ia, qb, sb, ib, scalars, labels

        # ── Stream boards in chunks to avoid holding 40 GB in RAM ─────
        for name in ("board_a", "board_b"):
            out_path = out / f"{name}.npy"
            print(f"  Converting {name} → {out_path}  (uint8, chunked) …",
                  flush=True)

            # Write header first, then fill row by row
            fp = np.lib.format.open_memmap(
                out_path, mode="w+",
                dtype=np.uint8,
                shape=(N, 12, 8, 8),
            )
            for start in range(0, N, chunk):
                end = min(start + chunk, N)
                fp[start:end] = f[name][start:end].astype(np.uint8)
                if (start // chunk) % 10 == 0:
                    pct = end / N * 100
                    print(f"    {name}: {pct:.1f}%  ({end:,}/{N:,})",
                          flush=True)
            del fp   # flush to disk

    # Report sizes
    total_mb = sum(
        (out / fn).stat().st_size
        for fn in ("board_a.npy", "board_b.npy", "scalars.npy", "labels.npy")
    ) / 1e6
    print(f"\nDone.  Output in {out_dir}/   total size: {total_mb:.0f} MB")
    print("Now update your dataset to use  ChessNpyDataset  and re-run training.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5",  default="data/dataset.h5")
    ap.add_argument("--out", default="data/npy")
    ap.add_argument("--chunk", type=int, default=65_536,
                    help="Rows to read from HDF5 at a time (default 65536)")
    args = ap.parse_args()
    convert(args.h5, args.out, args.chunk)


if __name__ == "__main__":
    main()