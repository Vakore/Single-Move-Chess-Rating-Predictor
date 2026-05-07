# Chess Move Rating Predictor

Predicts the probability that a given chess move was made by a player of each
rating tier (400–2600 in 100-point steps) using a CNN+MLP neural network trained
on Lichess rapid games.

---

## Project layout

```
chess_rating_predictor/
├── config.py           Central hyperparameters and paths
├── download_pgns.py    Step 1 – fetch Lichess PGN archives
├── board_features.py   Position feature computation (Stockfish wrapper + utilities)
├── label_dataset.py    Step 2 – label PGNs → HDF5 dataset
├── dataset.py          PyTorch Dataset / DataLoader
├── model.py            Neural network architecture
├── train_model.py      Step 3 – train the model
├── inference.py        Load a trained model and run predictions
└── requirements.txt
```

---

## Prerequisites

### 1. Python packages
```bash
pip install -r requirements.txt
```

### 2. Stockfish binary
```bash
# Ubuntu / Debian
sudo apt install stockfish

# macOS
brew install stockfish

# Windows – download from https://stockfishchess.org/download/
# Then set STOCKFISH_PATH in config.py or the environment variable:
export STOCKFISH_PATH=/path/to/stockfish
```

### 3. (Recommended) GPU
PyTorch with CUDA dramatically speeds up training.  Install from https://pytorch.org/.

---

## Step 1 – Download PGNs

```bash
# Download 3 months of rapid games (~50 k games per month cap)
python download_pgns.py --months 2024-01 2024-02 2024-03 --max-games 50000

# Or get a full month (can be millions of games – use --max-games to cap)
python download_pgns.py --months 2024-06 --max-games 200000
```

Files land in `data/pgns/rapid_YYYY-MM.pgn`.

**Recommended starting corpus:** 2024-01 through 2024-06, 50 k games each
→ ~300 k games, ~15–20 M positions before move-count filter.

---

## Step 2 – Label the dataset

```bash
# Single-threaded (simplest)
python label_dataset.py

# Parallel – one Stockfish engine per worker (faster on multi-core machines)
python label_dataset.py --workers 4

# Limit total games processed
python label_dataset.py --max-games 150000 --workers 4
```

Output: `data/dataset.h5`

**Time estimate:** ~2–5 seconds per game at depth-18 with multipv=5.
150 k games ≈ 4–8 hours on a modern CPU with 4 workers.

### Caching note
`board_features.py` caches Stockfish results keyed by FEN string in a
thread-local dict.  This is most effective for opening positions (same FEN
appears across thousands of games) and automatically avoids recomputing
transpositions.

---

## Step 3 – Train the model

```bash
# Default training (30 epochs, batch 512, lr 3e-4)
python train_model.py

# Custom settings
python train_model.py --epochs 60 --lr 5e-4 --batch-size 1024 --workers 8

# Resume from checkpoint
python train_model.py --resume

# Evaluate only
python train_model.py --eval-only
```

Outputs:
- `chess_rating_model.pt` – best checkpoint (saves every time val loss improves)
- `training_log.csv`      – per-epoch metrics

---

## Architecture

```
BoardEncoder (CNN, shared weights)
  Conv 12→64  BN ReLU    ┐
  Conv 64→128 BN ReLU    │ applied to board_before AND board_after
  Conv 128→128 BN ReLU   │
  GlobalAvgPool → 128-d  ┘

ScalarEncoder (MLP)
  Input 12-d: [turn, move_number, castling×4, qa, sa, ia, qb, sb, ib]
  Linear 12→64 ReLU → Linear 64→64 ReLU → 64-d

Head
  Concat(128+128+64) = 320-d
  Linear 320→256 BN ReLU Dropout(0.3)
  Linear 256→128 BN ReLU Dropout(0.2)
  Linear 128→23   (logits, one per rating tier)
```

Total parameters: ~490 k (intentionally small to avoid overfitting on
the per-move labelling noise inherent in this task).

---

## Feature definitions

| Feature | Description |
|---------|-------------|
| `turn` | 0 = White to move, 1 = Black to move |
| `move_number` | `(ply/2) / 100`, clamped to [0, 1] |
| `castling` | 4 binary flags: wK, wQ, bK, bQ |
| `board_a/b` | 12×8×8 piece-plane encoding before/after move |
| `PositionQuality` | Stockfish eval at depth 18; mate-in-X mapped to `100*(clamp(10-X,2,10)/2)` |
| `PositionSharp` | Mean of (attacked-piece pressure, king-danger ratio, top-move cp spread) |
| `PositionIntuitive` | Mean absolute cp difference between depth-18 and depth-5 top-5 move evals |

---

## Inference

```python
from inference import RatingPredictor

predictor = RatingPredictor("chess_rating_model.pt")

# From FEN + UCI move
probs = predictor.predict_fen(
    fen_before="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    uci_move="e7e5",
)

for tier, p in sorted(probs.items()):
    print(f"  {tier}: {p:.3f}")

# Or from a python-chess Board + Move object
import chess
board = chess.Board()
move  = chess.Move.from_uci("e2e4")
probs = predictor.predict(board, move, ply=0)
```

---

## Tips

- **GPU training:** `DEVICE = "cuda"` in `config.py` (auto-falls back to cpu).
- **Dataset too large:** Lower `MAX_GAMES` in `config.py` or pass `--max-games`.
- **Faster labelling:** Increase `--workers`. Each worker spawns its own Stockfish
  process.  Set to the number of physical CPU cores.
- **Lower DEPTH_N:** Reducing from 18 to 12 cuts analysis time ~4×.  Quality
  degrades somewhat for PositionQuality/Sharpness features.
- **Adjusting label smoothing / class weights:** Edit `train_model.py`; the
  rating distribution is highly skewed (most games are 1000–1800).
