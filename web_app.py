"""
web_app.py
----------
Flask web interface for the Chess Rating Predictor.
Uses Server-Sent Events (SSE) to stream analysis progress move-by-move.

Install:  pip install flask
Run:      python web_app.py
Open:     http://localhost:5000
"""

import io
import json
import os
import re
import urllib.request
from collections import Counter

import chess
import chess.pgn
from flask import Flask, Response, request, jsonify, send_from_directory

from config import RATING_TIERS, MODEL_PATH, MAX_MOVES_GAME
from board_features import compute_board_features
from inference import RatingPredictor

app = Flask(__name__)

print("Loading model ...", flush=True)
predictor = RatingPredictor(MODEL_PATH)
print("Model ready.", flush=True)

HERE = os.path.dirname(os.path.abspath(__file__))


# ── Helpers ───────────────────────────────────────────────────────────────────

def expected_elo(probs: dict) -> float:
    return sum(tier * p for tier, p in probs.items())

def mode_elo(per_move_best: list[int]) -> int:
    """Most frequently predicted tier across all moves."""
    if not per_move_best:
        return 0
    return Counter(per_move_best).most_common(1)[0][0]

def fetch_lichess_pgn(url: str) -> str:
    match = re.search(r"lichess\.org/([A-Za-z0-9]{8})", url)
    if not match:
        raise ValueError("Invalid Lichess URL. Expected: https://lichess.org/XXXXXXXX")
    gid     = match.group(1)
    api_url = f"https://lichess.org/game/export/{gid}?format=pgn&clocks=false&evals=false"
    req     = urllib.request.Request(api_url, headers={"Accept": "application/x-chess-pgn"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8")


# ── SSE analysis stream ───────────────────────────────────────────────────────

def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

def analyze_stream(pgn_text: str):
    """Generator: yields SSE strings as each move is analyzed."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        yield _sse("error", {"message": "Could not parse PGN."})
        return

    h = game.headers
    moves_list = list(game.mainline_moves())
    total      = min(len(moves_list), MAX_MOVES_GAME * 2)

    # Send header info immediately
    yield _sse("header", {
        "white_name":       h.get("White",    "White"),
        "black_name":       h.get("Black",    "Black"),
        "white_elo_actual": h.get("WhiteElo", "?"),
        "black_elo_actual": h.get("BlackElo", "?"),
        "event":            h.get("Event",    ""),
        "date":             h.get("Date",     ""),
        "result":           h.get("Result",   "*"),
        "total_moves":      total,
    })

    board      = game.board()
    prev_feat  = compute_board_features(board)
    init_feat  = prev_feat

    yield _sse("init_feat", {
        "quality":   round(float(init_feat["quality"]),   2),
        "sharpness": round(float(init_feat["sharpness"]), 4),
        "intuitive": round(float(init_feat["intuitive"]), 4),
    })

    moves_out      = []
    white_best     = []   # per-move argmax tier
    black_best     = []
    white_probs_sum = {t: 0.0 for t in RATING_TIERS}
    black_probs_sum = {t: 0.0 for t in RATING_TIERS}

    for ply, move in enumerate(moves_list):
        if ply >= MAX_MOVES_GAME * 2:
            break

        turn       = 0 if board.turn == chess.WHITE else 1
        san        = board.san(move)
        fen_before = board.fen()
        feat_a     = prev_feat

        board.push(move)
        fen_after = board.fen()
        feat_b    = compute_board_features(board)
        prev_feat = feat_b

        probs    = predictor.predict(chess.Board(fen_before), move, ply)
        pred_elo = round(expected_elo(probs))
        best_tier = max(probs, key=probs.get)

        if turn == 0:
            white_best.append(best_tier)
            for t in RATING_TIERS:
                white_probs_sum[t] += probs[t]
        else:
            black_best.append(best_tier)
            for t in RATING_TIERS:
                black_probs_sum[t] += probs[t]

        mv_data = {
            "ply":         ply,
            "move_num":    (ply // 2) + 1,
            "turn":        turn,
            "san":         san,
            "uci":         move.uci(),
            "fen_before":  fen_before,
            "fen_after":   fen_after,
            "quality_a":   round(float(feat_a["quality"]),   2),
            "sharpness_a": round(float(feat_a["sharpness"]), 4),
            "intuitive_a": round(float(feat_a["intuitive"]), 4),
            "quality_b":   round(float(feat_b["quality"]),   2),
            "sharpness_b": round(float(feat_b["sharpness"]), 4),
            "intuitive_b": round(float(feat_b["intuitive"]), 4),
            "probs":       {str(k): round(v, 5) for k, v in probs.items()},
            "pred_elo":    pred_elo,
            "best_tier":   best_tier,
        }
        moves_out.append(mv_data)

        # Stream progress after each move
        yield _sse("move", {
            "move":      mv_data,
            "completed": ply + 1,
            "total":     total,
        })

    # Final summary
    def avg_probs(probs_sum, n):
        if n == 0:
            return {str(t): 0.0 for t in RATING_TIERS}
        return {str(t): round(probs_sum[t] / n, 5) for t in RATING_TIERS}

    nw = len(white_best)
    nb = len(black_best)

    yield _sse("done", {
        "white_pred": {
            "expected_elo": round(expected_elo({t: white_probs_sum[t]/nw for t in RATING_TIERS})) if nw else 0,
            "mode_elo":     mode_elo(white_best),
            "avg_probs":    avg_probs(white_probs_sum, nw),
        },
        "black_pred": {
            "expected_elo": round(expected_elo({t: black_probs_sum[t]/nb for t in RATING_TIERS})) if nb else 0,
            "mode_elo":     mode_elo(black_best),
            "avg_probs":    avg_probs(black_probs_sum, nb),
        },
    })


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")

@app.route("/api/lichess", methods=["POST"])
def api_lichess():
    data = request.get_json(force=True)
    url  = (data.get("url") or "").strip()
    try:
        pgn = fetch_lichess_pgn(url)
        return jsonify({"pgn": pgn})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(force=True)
    pgn  = (data.get("pgn") or "").strip()
    if not pgn:
        return jsonify({"error": "No PGN provided."}), 400

    def generate():
        try:
            yield from analyze_stream(pgn)
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    print("Starting Chess Rating Predictor web interface ...")
    print("Open http://localhost:5000 in your browser.")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
