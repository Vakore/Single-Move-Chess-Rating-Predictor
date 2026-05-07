"""
board_features.py
-----------------
Computes per-position features from a python-chess Board + Stockfish:

  PositionQuality    – clamped Stockfish centipawn/mate evaluation
  PositionSharp      – attacked-piece count + king-safety + move-score spread
  PositionIntuitive  – delta in move rankings between depth-N and depth-M eval

Also provides:
  board_to_tensor()  – 12 × 8 × 8 numpy float32 array (one plane per piece type/colour)
"""

from __future__ import annotations

import math
import threading
from functools import lru_cache
from typing import Optional

import chess
import chess.engine
import numpy as np

from config import DEPTH_N, DEPTH_M, MULTIPV, STOCKFISH_PATH

# ── Stockfish engine (one per thread) ────────────────────────────────────────

_engine_local = threading.local()

def _get_engine() -> chess.engine.SimpleEngine:
    if not hasattr(_engine_local, "engine"):
        _engine_local.engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    return _engine_local.engine


def close_engine():
    if hasattr(_engine_local, "engine"):
        _engine_local.engine.quit()
        del _engine_local.engine


# ── Centipawn helpers ─────────────────────────────────────────────────────────

def _score_to_cp(score: chess.engine.PovScore, board: chess.Board) -> float:
    """
    Convert a PovScore to a single centipawn float from White's perspective.
    Mate scores are mapped to ±10_000 cp equivalents.
    """
    if score.is_mate():
        mate_in = score.white().mate()
        return math.copysign(10_000, mate_in)
    return score.white().score()   # already in cp from white's PoV


def _mate_to_quality(mate_in_x: int) -> float:
    """
    PositionQuality for forced-mate positions.
    mate_in_x is *positive* for the side to move winning.
    Formula: 100 * constrain(10 - |X|, 2, 10) / 2
    """
    clamped = max(2, min(10, 10 - abs(mate_in_x)))
    return 100.0 * clamped / 2.0   # range [100, 500] – caller normalises later


# ── Main analysis cache (FEN → dict) ─────────────────────────────────────────
# Thread-local to avoid race conditions during parallel labelling.
_analysis_cache_local = threading.local()

def _cache() -> dict:
    if not hasattr(_analysis_cache_local, "d"):
        _analysis_cache_local.d = {}
    return _analysis_cache_local.d


# ── Piece-plane index ─────────────────────────────────────────────────────────
# Plane order: P N B R Q K p n b r q k  (upper=white, lower=black)
_PIECE_TO_PLANE = {
    (chess.PAWN,   chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4,
    (chess.KING,   chess.WHITE): 5,
    (chess.PAWN,   chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,
    (chess.KING,   chess.BLACK): 11,
}


def board_to_tensor(board: chess.Board) -> np.ndarray:
    """Return a (12, 8, 8) float32 tensor representing the board."""
    tensor = np.zeros((12, 8, 8), dtype=np.float32)
    for sq, piece in board.piece_map().items():
        plane = _PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        row, col = divmod(sq, 8)
        tensor[plane, row, col] = 1.0
    return tensor


# ── Sharpness helper ─────────────────────────────────────────────────────────

def _compute_sharpness(board: chess.Board, multi_pv_scores: list[float]) -> float:
    """
    PositionSharp ∈ [0, 1] (roughly).

    Components:
      1. attacked_pressure  – fraction of pieces that are attacked by the opponent
      2. king_danger        – attackers within the 3×3 king zone, normalised
      3. score_spread       – (best_score - 5th_score) / 1000, capped at 1
    """
    us   = board.turn
    them = not us

    # 1. attacked_pressure
    our_pieces   = list(board.pieces(chess.PAWN,   us)   | board.pieces(chess.KNIGHT, us) |
                        board.pieces(chess.BISHOP, us)   | board.pieces(chess.ROOK,   us) |
                        board.pieces(chess.QUEEN,  us)   | board.pieces(chess.KING,   us))
    attacked     = sum(1 for sq in our_pieces if board.is_attacked_by(them, sq))
    atk_pressure = attacked / max(len(our_pieces), 1)

    # 2. king_danger
    king_sq    = board.king(us)
    king_file  = chess.square_file(king_sq)
    king_rank  = chess.square_rank(king_sq)
    zone_sqs   = [
        chess.square(f, r)
        for f in range(max(0, king_file - 1), min(8, king_file + 2))
        for r in range(max(0, king_rank - 1), min(8, king_rank + 2))
    ]
    attackers_near = sum(1 for sq in zone_sqs if board.is_attacked_by(them, sq))
    king_danger    = min(attackers_near / 9.0, 1.0)

    # 3. score_spread  (best – 5th-best, in cp, normalised by 1000)
    if len(multi_pv_scores) >= 2:
        spread = (multi_pv_scores[0] - multi_pv_scores[-1]) / 1000.0
        spread = max(0.0, min(spread, 1.0))
    else:
        spread = 0.0

    return (atk_pressure + king_danger + spread) / 3.0


# ── Main feature computation ──────────────────────────────────────────────────

def compute_board_features(board: chess.Board) -> dict:
    """
    Returns a dict with:
        quality     float ∈ [-500, 500]   (centipawns / mate mapping)
        sharpness   float ∈ [0, 1]
        intuitive   float ∈ [0, 1]
    Results are cached by FEN.
    """
    fen = board.fen()
    cache = _cache()
    if fen in cache:
        return cache[fen]

    engine = _get_engine()

    # ── Deep analysis (depth N, multipv) ──────────────────────────────────
    n_legal = board.legal_moves.count()
    pv_count = min(MULTIPV, n_legal)

    if pv_count == 0:
        # Terminal position
        result = {"quality": 0.0, "sharpness": 0.0, "intuitive": 0.0}
        cache[fen] = result
        return result

    info_deep = engine.analyse(
        board, chess.engine.Limit(depth=DEPTH_N), multipv=pv_count
    )
    info_shallow = engine.analyse(
        board, chess.engine.Limit(depth=DEPTH_M), multipv=pv_count
    )

    # ── PositionQuality ───────────────────────────────────────────────────
    top_score = info_deep[0]["score"]
    if top_score.is_mate():
        mate_in = top_score.white().mate()
        quality = _mate_to_quality(mate_in) * (1 if mate_in > 0 else -1)
    else:
        quality = float(np.clip(top_score.white().score(), -500, 500))

    # ── Multi-PV scores for sharpness ─────────────────────────────────────
    deep_scores: list[float] = []
    deep_moves:  list[chess.Move] = []
    for info in info_deep:
        sc = info["score"]
        cp = (_mate_to_quality(sc.white().mate()) * (1 if sc.white().mate() > 0 else -1)
              if sc.is_mate() else float(sc.white().score() or 0))
        deep_scores.append(cp)
        if "pv" in info and info["pv"]:
            deep_moves.append(info["pv"][0])

    sharpness = _compute_sharpness(board, deep_scores)

    # ── PositionIntuitive ─────────────────────────────────────────────────
    # For each top move at depth N, find its shallow eval and compare.
    # intuitive = mean absolute difference / 1000, capped at 1.
    shallow_move_to_cp: dict[chess.Move, float] = {}
    for info in info_shallow:
        if "pv" in info and info["pv"]:
            sc = info["score"]
            cp = (_mate_to_quality(sc.white().mate()) * (1 if sc.white().mate() > 0 else -1)
                  if sc.is_mate() else float(sc.white().score() or 0))
            shallow_move_to_cp[info["pv"][0]] = cp

    diffs = []
    for i, mv in enumerate(deep_moves):
        if mv in shallow_move_to_cp:
            diffs.append(abs(deep_scores[i] - shallow_move_to_cp[mv]))
    intuitive = min(float(np.mean(diffs)) / 1000.0, 1.0) if diffs else 0.0

    result = {
        "quality":   quality,
        "sharpness": sharpness,
        "intuitive": intuitive,
    }
    cache[fen] = result
    return result


def extract_castling_rights(board: chess.Board) -> np.ndarray:
    """Return 4-element float32 array: [wK, wQ, bK, bQ] castling rights."""
    return np.array([
        float(board.has_kingside_castling_rights(chess.WHITE)),
        float(board.has_queenside_castling_rights(chess.WHITE)),
        float(board.has_kingside_castling_rights(chess.BLACK)),
        float(board.has_queenside_castling_rights(chess.BLACK)),
    ], dtype=np.float32)
