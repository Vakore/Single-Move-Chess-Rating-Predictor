"""
check_dataset.py
----------------
Sanity-checks the converted npy dataset.

Usage:
    python check_dataset.py
"""

import os
import numpy as np

NPY_DIR = os.path.join("data", "npy")

def main():
    print("Loading arrays ...")
    scalars = np.load(os.path.join(NPY_DIR, "scalars.npy"))
    labels  = np.load(os.path.join(NPY_DIR, "labels.npy"))
    board_a = np.load(os.path.join(NPY_DIR, "board_a.npy"), mmap_mode="r")
    board_b = np.load(os.path.join(NPY_DIR, "board_b.npy"), mmap_mode="r")

    N = len(labels)
    print(f"\nTotal samples : {N:,}")
    print(f"board_a shape : {board_a.shape}  dtype={board_a.dtype}")
    print(f"board_b shape : {board_b.shape}  dtype={board_b.dtype}")
    print(f"scalars shape : {scalars.shape}  dtype={scalars.dtype}")
    print(f"labels  shape : {labels.shape}   dtype={labels.dtype}")

    print(f"\nLabel range   : {labels.min()} – {labels.max()}  (expected 0–22)")

    counts = np.bincount(labels.astype(np.int64), minlength=23)
    print("\nRating class distribution:")
    tiers = list(range(400, 2700, 100))
    for i, (tier, cnt) in enumerate(zip(tiers, counts)):
        bar = "#" * (cnt * 40 // max(counts.max(), 1))
        print(f"  {tier:4d} (cls {i:2d}): {cnt:8,}  {bar}")

    print(f"\nScalar sample [0]:\n  {scalars[0]}")
    print(f"  (turn, move_num, wK, wQ, bK, bQ, qa, sa, ia, qb, sb, ib)")

    print(f"\nScalar ranges:")
    col_names = ["turn","move_num","wK","wQ","bK","bQ","qa","sa","ia","qb","sb","ib"]
    for i, name in enumerate(col_names):
        col = scalars[:, i]
        print(f"  {name:10s}: min={col.min():.3f}  max={col.max():.3f}  mean={col.mean():.3f}")

    print(f"\nBoard_a sample [0] unique values: {np.unique(board_a[0])}")
    print(f"Board_b sample [0] unique values: {np.unique(board_b[0])}")
    print(f"Board_a pieces on board [0]: {board_a[0].sum()}")

    print("\nAll checks done.")

if __name__ == "__main__":
    main()