"""
Central configuration for the chess rating predictor pipeline.
"""
import os

# ─── Stockfish ───────────────────────────────────────────────────────────────
STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", r"STOCKFISH PATH HERE")
DEPTH_N        = 12   # deep eval depth (quality / sharpness / intuitive)
DEPTH_M        = 4    # shallow eval depth (intuitive comparison)
MULTIPV        = 5    # number of top moves to request

# ─── Rating tiers ────────────────────────────────────────────────────────────
RATING_MIN   = 400
RATING_MAX   = 2600
RATING_STEP  = 100
RATING_TIERS = list(range(RATING_MIN, RATING_MAX + RATING_STEP, RATING_STEP))
NUM_CLASSES  = len(RATING_TIERS)   # 23

def rating_to_class(raw_rating: int) -> int:
    """Clamp → round to nearest 100 → class index."""
    clamped = max(RATING_MIN, min(RATING_MAX, round(raw_rating / 100) * 100))
    return RATING_TIERS.index(clamped)

# ─── Dataset ─────────────────────────────────────────────────────────────────
DATA_DIR        = "data"
PGN_DIR         = os.path.join(DATA_DIR, "pgns")
HDF5_PATH       = os.path.join(DATA_DIR, "dataset.h5")
TRAIN_RATIO     = 0.90
MAX_GAMES       = 100_000   # cap to keep dataset manageable; set None for all
MAX_MOVES_GAME  = 120       # skip moves beyond this (endgame noise)

# ─── Training ────────────────────────────────────────────────────────────────
BATCH_SIZE      = 512
EPOCHS          = 30
LR              = 3e-4
WEIGHT_DECAY    = 1e-4
PATIENCE        = 5         # early-stopping patience (epochs)
MODEL_PATH      = "chess_rating_model.pt"
DEVICE          = "cuda"    # falls back to cpu in train_model.py

# ─── Board encoding ──────────────────────────────────────────────────────────
# 12 planes  (6 piece types × 2 colours)  ×  8×8 squares
BOARD_PLANES    = 12
BOARD_SIZE      = 8
