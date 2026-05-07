"""
label_dataset.py
----------------
Reads PGN files, runs Stockfish on each position, and writes a compact HDF5
dataset ready for training.

Schema per sample (one row = one half-move played in a real game):
    turn            int8        0=white, 1=black
    move_number     float32     (ply / 2) / 100, clamped [0, 1]
    castling        float32[4]  wK wQ bK bQ
    board_a         float32[12,8,8]   board BEFORE move
    qa, sa, ia      float32     quality / sharpness / intuitive BEFORE
    board_b         float32[12,8,8]   board AFTER move
    qb, sb, ib      float32     quality / sharpness / intuitive AFTER
    rating_class    int8        index into RATING_TIERS  (0 = 400, 22 = 2600)

Usage:
    python label_dataset.py                        # process all PGNs in data/pgns/
    python label_dataset.py --workers 4            # parallel (one engine per worker)
    python label_dataset.py --max-games 100000
"""

import argparse
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Iterator

import chess
import chess.pgn
import h5py
import numpy as np

from config import (
    PGN_DIR, HDF5_PATH, MAX_GAMES, MAX_MOVES_GAME,
    rating_to_class, NUM_CLASSES,
    BOARD_PLANES, BOARD_SIZE,
)
from board_features import (
    compute_board_features, board_to_tensor,
    extract_castling_rights, close_engine,
)

# ── HDF5 helpers ──────────────────────────────────────────────────────────────

CHUNK = 4096  # rows per HDF5 chunk

def _create_hdf5(path: str, capacity: int = 2_000_000) -> h5py.File:
    """Create (or truncate) an HDF5 file with resizable datasets."""
    f = h5py.File(path, "w")
    kw = dict(maxshape=(None,), chunks=(CHUNK,))
    f.create_dataset("turn",          shape=(0,), dtype="int8",    **kw)
    f.create_dataset("move_number",   shape=(0,), dtype="float32", **kw)
    f.create_dataset("castling",      shape=(0, 4), maxshape=(None, 4),
                     chunks=(CHUNK, 4), dtype="float32")
    f.create_dataset("board_a",       shape=(0, BOARD_PLANES, BOARD_SIZE, BOARD_SIZE),
                     maxshape=(None, BOARD_PLANES, BOARD_SIZE, BOARD_SIZE),
                     chunks=(CHUNK, BOARD_PLANES, BOARD_SIZE, BOARD_SIZE),
                     dtype="float32", compression="lzf")
    f.create_dataset("board_b",       shape=(0, BOARD_PLANES, BOARD_SIZE, BOARD_SIZE),
                     maxshape=(None, BOARD_PLANES, BOARD_SIZE, BOARD_SIZE),
                     chunks=(CHUNK, BOARD_PLANES, BOARD_SIZE, BOARD_SIZE),
                     dtype="float32", compression="lzf")
    for name in ("qa", "sa", "ia", "qb", "sb", "ib"):
        f.create_dataset(name, shape=(0,), dtype="float32", **kw)
    f.create_dataset("rating_class",  shape=(0,), dtype="int8",    **kw)
    return f


def _extend(f: h5py.File, batch: list[dict]):
    """Append a list of sample dicts to the open HDF5 file."""
    n   = len(batch)
    cur = f["turn"].shape[0]
    for ds_name in f:
        f[ds_name].resize(cur + n, axis=0)

    f["turn"]         [cur:] = np.array([s["turn"]        for s in batch], dtype="int8")
    f["move_number"]  [cur:] = np.array([s["move_number"] for s in batch], dtype="float32")
    f["castling"]     [cur:] = np.stack([s["castling"]    for s in batch])
    f["board_a"]      [cur:] = np.stack([s["board_a"]     for s in batch])
    f["board_b"]      [cur:] = np.stack([s["board_b"]     for s in batch])
    for key in ("qa", "sa", "ia", "qb", "sb", "ib"):
        f[key]        [cur:] = np.array([s[key]           for s in batch], dtype="float32")
    f["rating_class"] [cur:] = np.array([s["rating_class"] for s in batch], dtype="int8")


# ── PGN parsing ───────────────────────────────────────────────────────────────

def _iter_games(pgn_files: list[Path]) -> Iterator[tuple[chess.pgn.Game, int, int]]:
    """Yield (game, white_rating, black_rating) from a list of PGN files."""
    for pgn_path in pgn_files:
        with open(pgn_path, encoding="utf-8", errors="replace") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                try:
                    wr = int(game.headers.get("WhiteElo", "0"))
                    br = int(game.headers.get("BlackElo", "0"))
                    if wr < 400 or br < 400:
                        continue
                    yield game, wr, br
                except ValueError:
                    continue


# ── Per-game labelling ────────────────────────────────────────────────────────

def _label_game(
    game: chess.pgn.Game,
    white_rating: int,
    black_rating: int,
) -> list[dict]:
    """Return list of sample dicts for every (legal) move in the game."""
    samples = []
    board   = game.board()
    ply     = 0

    for move in game.mainline_moves():
        if ply >= MAX_MOVES_GAME * 2:
            break

        # Board A
        feat_a  = compute_board_features(board)
        tens_a  = board_to_tensor(board)
        casting = extract_castling_rights(board)
        turn    = 0 if board.turn == chess.WHITE else 1
        mn      = min(ply / 2 / 100.0, 1.0)
        rating  = white_rating if board.turn == chess.WHITE else black_rating
        rc      = rating_to_class(rating)

        # Apply move → Board B
        board.push(move)
        feat_b = compute_board_features(board)
        tens_b = board_to_tensor(board)

        samples.append({
            "turn":         turn,
            "move_number":  mn,
            "castling":     casting,
            "board_a":      tens_a,
            "qa":           feat_a["quality"],
            "sa":           feat_a["sharpness"],
            "ia":           feat_a["intuitive"],
            "board_b":      tens_b,
            "qb":           feat_b["quality"],
            "sb":           feat_b["sharpness"],
            "ib":           feat_b["intuitive"],
            "rating_class": rc,
        })
        ply += 1

    return samples


# ── Worker (runs in child process) ────────────────────────────────────────────

def _worker_label_game(args):
    """Top-level function (picklable) for ProcessPoolExecutor."""
    # BUG FIX: use StringExporter (not FileExporter + StringIO) to deserialize.
    # StringExporter is the correct API for producing a PGN string; FileExporter
    # is for writing to a real file handle.  When the round-trip used
    # FileExporter → sio.getvalue(), some python-chess versions wrote only the
    # header block to the StringIO, so read_game() in the worker received a
    # game with no moves and _label_game() always returned [].
    game_pgn_str, white_rating, black_rating = args
    import io
    import chess.pgn
    game = chess.pgn.read_game(io.StringIO(game_pgn_str))
    if game is None:
        return []
    samples = _label_game(game, white_rating, black_rating)
    close_engine()
    return samples


# ── Main ──────────────────────────────────────────────────────────────────────

def label(pgn_dir: str = PGN_DIR,
          out_path: str = HDF5_PATH,
          max_games: int | None = MAX_GAMES,
          workers: int = 1):

    pgn_files = sorted(Path(pgn_dir).glob("*.pgn"))
    if not pgn_files:
        raise FileNotFoundError(f"No PGN files found in {pgn_dir}")

    os.makedirs(Path(out_path).parent, exist_ok=True)
    hf = _create_hdf5(out_path)

    batch:       list[dict] = []
    BATCH_FLUSH  = 8_192
    games_done   = 0
    samples_done = 0
    errors_done  = 0
    t0           = time.time()

    def flush():
        nonlocal batch, samples_done
        if batch:
            _extend(hf, batch)
            samples_done += len(batch)
            batch = []

    print(f"Labelling PGNs from {pgn_dir} → {out_path}")
    print(f"Workers: {workers}  |  Max games: {max_games or 'unlimited'}")

    # ------------------------------------------------------------------
    # Wrap everything in try/finally so the HDF5 file is always closed
    # cleanly, even if an unhandled exception escapes the processing loop.
    # ------------------------------------------------------------------
    try:
        if workers <= 1:
            # ── Single-process path ───────────────────────────────────────
            for game, wr, br in _iter_games(pgn_files):
                if max_games and games_done >= max_games:
                    break
                samples = _label_game(game, wr, br)
                batch.extend(samples)
                games_done += 1
                if games_done % 500 == 0:
                    flush()
                    elapsed = time.time() - t0
                    print(f"  games={games_done:,}  samples={samples_done:,}  "
                          f"elapsed={elapsed:.0f}s  "
                          f"({games_done / elapsed:.1f} games/s)")

        else:
            # ── Multi-process path ────────────────────────────────────────
            # BUG FIX: serialize with StringExporter (not FileExporter+StringIO).
            # StringExporter.result() reliably returns the full PGN text
            # including headers AND moves.  FileExporter is designed for
            # real file handles and its interaction with StringIO was the
            # root cause of every worker returning an empty sample list.

            def _make_tasks():
                nonlocal games_done
                for game, wr, br in _iter_games(pgn_files):
                    if max_games and games_done >= max_games:
                        return
                    # ← KEY FIX: StringExporter instead of FileExporter
                    pgn_str = game.accept(
                        chess.pgn.StringExporter(
                            headers=True, variations=True, comments=True
                        )
                    )
                    yield pgn_str, wr, br

            task_iter = _make_tasks()

            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {}

                # Seed the pool with 2× workers tasks
                for _ in range(workers * 2):
                    try:
                        task = next(task_iter)
                        futures[pool.submit(_worker_label_game, task)] = True
                        games_done += 1
                    except StopIteration:
                        break

                while futures:
                    for fut in as_completed(list(futures.keys())):
                        del futures[fut]

                        # BUG FIX: catch per-worker exceptions so a single
                        # bad game (e.g. corrupt PGN, Stockfish hiccup) does
                        # not abort the entire run.
                        try:
                            result = fut.result()
                            batch.extend(result)
                        except Exception as exc:
                            errors_done += 1
                            print(f"  [worker error #{errors_done}] {exc}")

                        if len(batch) >= BATCH_FLUSH:
                            flush()

                        # Submit the next task while staying under max_games
                        if not (max_games and games_done >= max_games):
                            try:
                                task = next(task_iter)
                                futures[pool.submit(_worker_label_game, task)] = True
                                games_done += 1
                            except StopIteration:
                                pass

                        if games_done % 500 == 0:
                            elapsed = time.time() - t0
                            print(f"  games={games_done:,}  "
                                  f"samples={samples_done + len(batch):,}  "
                                  f"elapsed={elapsed:.0f}s")

                        break  # re-check outer while with updated futures dict

    finally:
        # Always flush remaining samples and close the file.
        flush()
        hf.close()

    elapsed = time.time() - t0
    if errors_done:
        print(f"  ({errors_done:,} games skipped due to worker errors)")
    print(f"\nDone.  {games_done:,} games → {samples_done:,} samples  ({elapsed:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn-dir",   default=PGN_DIR)
    ap.add_argument("--out",       default=HDF5_PATH)
    ap.add_argument("--max-games", type=int, default=MAX_GAMES)
    ap.add_argument("--workers",   type=int, default=1,
                    help="Parallel Stockfish workers (each gets its own engine)")
    args = ap.parse_args()
    label(args.pgn_dir, args.out, args.max_games, args.workers)


if __name__ == "__main__":
    main()