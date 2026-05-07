"""
train_model.py
--------------
Trains ChessRatingNet on the labelled npy dataset.

Changes from v2:
  - ReduceLROnPlateau replaces CosineAnnealingLR (adapts to actual val loss)
  - Shuffled train/val split to avoid same-game data leakage

Usage:
    python train_model.py --epochs 60 --lr 1e-4 --batch-size 1024 --workers 2
    python train_model.py --resume
    python train_model.py --eval-only
"""

import argparse
import csv
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import (
    EPOCHS, LR, WEIGHT_DECAY, PATIENCE, MODEL_PATH, DEVICE,
    BATCH_SIZE, NUM_CLASSES,
)
from dataset import get_dataloaders
from model import build_model, count_params


# ── Metric helpers ────────────────────────────────────────────────────────────

def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def within_n_tiers(logits: torch.Tensor, labels: torch.Tensor, n: int) -> float:
    preds = logits.argmax(dim=1)
    return (preds - labels).abs().le(n).float().mean().item()


# ── Training loop ─────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training)
    total_loss = total_acc = total_w1 = total_w2 = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for board_a, board_b, scalars, labels in loader:
            board_a = board_a.to(device, non_blocking=True)
            board_b = board_b.to(device, non_blocking=True)
            scalars = scalars.to(device, non_blocking=True)
            labels  = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(board_a, board_b, scalars)
            loss   = criterion(logits, labels)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            total_acc  += accuracy(logits, labels)
            total_w1   += within_n_tiers(logits, labels, 1)
            total_w2   += within_n_tiers(logits, labels, 2)
            n_batches  += 1

    n = max(n_batches, 1)
    return {"loss": total_loss/n, "acc": total_acc/n, "w1": total_w1/n, "w2": total_w2/n}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy-dir",    default=os.path.join("data", "npy"))
    ap.add_argument("--out",        default=MODEL_PATH)
    ap.add_argument("--epochs",     type=int,   default=EPOCHS)
    ap.add_argument("--lr",         type=float, default=LR)
    ap.add_argument("--batch-size", type=int,   default=BATCH_SIZE)
    ap.add_argument("--workers",    type=int,   default=2)
    ap.add_argument("--patience",   type=int,   default=10)
    ap.add_argument("--resume",     action="store_true")
    ap.add_argument("--eval-only",  action="store_true")
    args = ap.parse_args()

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading dataset ...")
    train_loader, val_loader = get_dataloaders(
        npy_dir=args.npy_dir, batch_size=args.batch_size, num_workers=args.workers
    )
    print(f"  train batches: {len(train_loader):,}   val batches: {len(val_loader):,}")

    model     = build_model().to(device)
    print(f"Parameters: {count_params(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)

    # ReduceLROnPlateau: halve LR after 3 epochs of no val improvement
    # much better than cosine when early stopping is in play
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6, verbose=True
    )

    start_epoch   = 0
    best_val_loss = float("inf")
    patience_cnt  = 0
    log_path      = "training_log.csv"

    if args.resume and Path(args.out).exists():
        ckpt = torch.load(args.out, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch   = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"Resumed from epoch {start_epoch}, best val loss {best_val_loss:.4f}")

    if args.eval_only:
        va = run_epoch(model, val_loader, criterion, None, device, training=False)
        print(f"Val  loss={va['loss']:.4f}  acc={va['acc']:.4f}  "
              f"w1={va['w1']:.4f}  w2={va['w2']:.4f}")
        return

    write_header = not Path(log_path).exists() or start_epoch == 0
    log_fh = open(log_path, "a", newline="")
    writer = csv.DictWriter(log_fh, fieldnames=[
        "epoch", "lr", "train_loss", "train_acc", "train_w1", "train_w2",
        "val_loss", "val_acc", "val_w1", "val_w2"
    ])
    if write_header:
        writer.writeheader()

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        va = run_epoch(model, val_loader,   criterion, None,      device, training=False)

        scheduler.step(va["loss"])
        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        print(
            f"Ep {epoch+1:03d}/{args.epochs}  lr={lr_now:.2e}  "
            f"train loss={tr['loss']:.4f} acc={tr['acc']:.4f} w1={tr['w1']:.4f}  |  "
            f"val loss={va['loss']:.4f} acc={va['acc']:.4f} "
            f"w1={va['w1']:.4f} w2={va['w2']:.4f}  ({elapsed:.0f}s)"
        )
        writer.writerow({
            "epoch": epoch+1, "lr": lr_now,
            "train_loss": round(tr["loss"],5), "train_acc": round(tr["acc"],5),
            "train_w1":   round(tr["w1"], 5),  "train_w2":  round(tr["w2"],5),
            "val_loss":   round(va["loss"],5), "val_acc":   round(va["acc"],5),
            "val_w1":     round(va["w1"], 5),  "val_w2":    round(va["w2"],5),
        })
        log_fh.flush()

        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            patience_cnt  = 0
            torch.save({
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_loss":  best_val_loss,
            }, args.out)
            print(f"  ✓ Saved best model (val_loss={best_val_loss:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement.")
                break

    log_fh.close()
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Model saved to {args.out}  |  Log saved to {log_path}")


if __name__ == "__main__":
    main()