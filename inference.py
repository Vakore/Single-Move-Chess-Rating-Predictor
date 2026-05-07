"""
inference.py
------------
Load a trained model and predict the rating tier distribution for a given
board position + move.

Example usage:
    from inference import RatingPredictor
    predictor = RatingPredictor("chess_rating_model.pt")
    probs = predictor.predict_fen(
        fen_before = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        uci_move   = "e7e5",
    )
    # probs is a dict: {400: 0.01, 500: 0.02, ..., 2600: 0.04}
"""

import torch
import numpy as np
import chess

from config import MODEL_PATH, RATING_TIERS, DEVICE
from model import build_model
from board_features import (
    compute_board_features, board_to_tensor, extract_castling_rights
)


class RatingPredictor:
    def __init__(self, model_path: str = MODEL_PATH):
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(model_path, map_location=self.device)
        self.model = build_model().to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        board_before: chess.Board,
        move:         chess.Move,
        ply:          int,
    ) -> dict[int, float]:
        """
        Returns dict mapping each rating tier to its predicted probability.

        Parameters
        ----------
        board_before : chess.Board   position BEFORE the move
        move         : chess.Move    the move played
        ply          : int           half-move number (0-indexed)
        """
        feat_a  = compute_board_features(board_before)
        tens_a  = board_to_tensor(board_before)
        casting = extract_castling_rights(board_before)
        turn    = 0.0 if board_before.turn == chess.WHITE else 1.0
        mn      = min(ply / 2 / 100.0, 1.0)

        board_after = board_before.copy()
        board_after.push(move)
        feat_b = compute_board_features(board_after)
        tens_b = board_to_tensor(board_after)

        scalars = np.array([
            turn, mn, *casting,
            feat_a["quality"] / 500.0,
            feat_a["sharpness"],
            feat_a["intuitive"],
            feat_b["quality"] / 500.0,
            feat_b["sharpness"],
            feat_b["intuitive"],
        ], dtype=np.float32)

        ba = torch.from_numpy(tens_a).unsqueeze(0).to(self.device)
        bb = torch.from_numpy(tens_b).unsqueeze(0).to(self.device)
        sc = torch.from_numpy(scalars).unsqueeze(0).to(self.device)

        logits = self.model(ba, bb, sc)            # (1, NUM_CLASSES)
        probs  = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        return {tier: float(p) for tier, p in zip(RATING_TIERS, probs)}

    def predict_fen(self, fen_before: str, uci_move: str) -> dict[int, float]:
        """Convenience wrapper for FEN + UCI move string."""
        board = chess.Board(fen_before)
        move  = chess.Move.from_uci(uci_move)
        # Estimate ply from fullmove counter (rough)
        ply   = (board.fullmove_number - 1) * 2 + (0 if board.turn == chess.WHITE else 1)
        return self.predict(board, move, ply)
