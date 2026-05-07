"""
dataset.py
----------
PyTorch Dataset / DataLoader wrappers.

v3 fixes:
  - Indices are SHUFFLED before train/val split to prevent same-game
    positional data leaking across the boundary
  - Mmap opened lazily per worker (picklable on Windows spawn)

Run  convert_to_npy.py  once before training to produce data/npy/*.npy.
"""

import math
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler

from config import TRAIN_RATIO, BATCH_SIZE

NPY_DIR = os.path.join("data", "npy")


class ChessNpyDataset(Dataset):
    def __init__(
        self,
        board_a_path: str,
        board_b_path: str,
        scalars_path: str,
        labels_path:  str,
    ):
        for p in (board_a_path, board_b_path, scalars_path, labels_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Missing: {p}\nRun  python convert_to_npy.py  first."
                )

        # Paths only — mmap opened lazily so object stays picklable on Windows
        self._board_a_path = board_a_path
        self._board_b_path = board_b_path
        self._board_a      = None
        self._board_b      = None

        print("  Loading scalars and labels into RAM ...", flush=True)
        self._scalars = np.load(scalars_path)   # float32 (N, 12)
        self._labels  = np.load(labels_path)    # int8    (N,)
        self._len     = len(self._labels)

        scalar_mb = (self._scalars.nbytes + self._labels.nbytes) / 1e6
        print(f"  {self._len:,} samples  |  scalars {scalar_mb:.0f} MB (RAM)", flush=True)

    def _open_mmap(self):
        if self._board_a is None:
            self._board_a = np.load(self._board_a_path, mmap_mode="r")
            self._board_b = np.load(self._board_b_path, mmap_mode="r")

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        self._open_mmap()
        ba = self._board_a[idx].copy().astype(np.float32)
        bb = self._board_b[idx].copy().astype(np.float32)
        sc = self._scalars[idx].copy()
        lb = int(self._labels[idx])
        return (
            torch.from_numpy(ba),
            torch.from_numpy(bb),
            torch.from_numpy(sc),
            torch.tensor(lb, dtype=torch.long),
        )


def get_dataloaders(
    npy_dir:     str   = NPY_DIR,
    train_ratio: float = TRAIN_RATIO,
    batch_size:  int   = BATCH_SIZE,
    num_workers: int   = 2,
    seed:        int   = 42,
) -> tuple[DataLoader, DataLoader]:
    ds = ChessNpyDataset(
        board_a_path = os.path.join(npy_dir, "board_a.npy"),
        board_b_path = os.path.join(npy_dir, "board_b.npy"),
        scalars_path = os.path.join(npy_dir, "scalars.npy"),
        labels_path  = os.path.join(npy_dir, "labels.npy"),
    )
    n   = len(ds)
    rng = np.random.default_rng(seed)

    # Shuffle ALL indices before splitting — prevents same-game moves
    # from appearing on both sides of the train/val boundary
    idx   = rng.permutation(n).tolist()
    split = math.floor(n * train_ratio)

    train_loader = DataLoader(
        ds,
        batch_size         = batch_size,
        sampler            = SubsetRandomSampler(idx[:split]),
        num_workers        = num_workers,
        pin_memory         = True,
        persistent_workers = num_workers > 0,
    )
    val_loader = DataLoader(
        ds,
        batch_size         = batch_size * 2,
        sampler            = SubsetRandomSampler(idx[split:]),
        num_workers        = num_workers,
        pin_memory         = True,
        persistent_workers = num_workers > 0,
    )
    return train_loader, val_loader