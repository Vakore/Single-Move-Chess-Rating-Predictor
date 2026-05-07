"""
evaluate_model.py
-----------------
Benchmarks the trained model on fresh rated games from each rating tier.

User discovery: reads the local PGN files (data/pgns/) to extract player
names per tier — no unreliable API discovery needed.  Then fetches each
player's most recent rapid games from Lichess to get fresh (unseen) data.

Usage:
    python evaluate_model.py                          # 30 games/tier default
    python evaluate_model.py --games-per-tier 20
    python evaluate_model.py --out results.json

Time estimate: ~20 games x 23 tiers x ~40 moves = ~18,400 Stockfish calls
               approx 20-40 minutes
"""

import argparse
import io
import json
import os
import random
import sys
import time
import urllib.request
from collections import defaultdict, Counter

import chess
import chess.pgn

from config import (
    RATING_TIERS, MODEL_PATH, MAX_MOVES_GAME,
    rating_to_class, PGN_DIR,
)
from board_features import compute_board_features, close_engine
from inference import RatingPredictor


# -- User extraction from local PGNs ------------------------------------------

def _tier_window(tier):
    return max(400, tier - 50), min(2700, tier + 50)


def extract_users_from_pgns(pgn_dir, min_per_tier=20):
    """
    Scan local PGN files and collect player names per rating tier.
    Returns {tier: [username, ...]} with at least min_per_tier candidates.
    """
    tier_users = defaultdict(set)
    pgn_files  = sorted(
        [os.path.join(pgn_dir, f)
         for f in os.listdir(pgn_dir) if f.endswith(".pgn")]
    )
    if not pgn_files:
        return {}

    print(f"Scanning {len(pgn_files)} PGN file(s) for player names ...", flush=True)

    for pgn_path in pgn_files:
        with open(pgn_path, encoding="utf-8", errors="replace") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                h = game.headers
                for name_key, elo_key in [("White", "WhiteElo"), ("Black", "BlackElo")]:
                    name = h.get(name_key, "").strip()
                    if not name or name in ("?", ""):
                        continue
                    try:
                        elo = int(h.get(elo_key, "0"))
                    except ValueError:
                        continue
                    tier = max(400, min(2600, round(elo / 100) * 100))
                    tier_users[tier].add(name)

                if all(
                    len(tier_users.get(t, set())) >= min_per_tier * 3
                    for t in RATING_TIERS
                ):
                    break

    result = {tier: list(users) for tier, users in tier_users.items()}
    found  = sum(1 for t in RATING_TIERS if len(result.get(t, [])) >= min_per_tier)
    print(f"  Found candidates for {found}/{len(RATING_TIERS)} tiers.\n")
    return result


# -- Lichess game fetching -----------------------------------------------------

def lichess_get_pgn(username, max_games=20):
    """Fetch recent rated rapid games for a Lichess user."""
    url = (f"https://lichess.org/api/games/user/{username}"
           f"?rated=true&perfType=rapid&max={max_games}"
           f"&clocks=false&evals=false")
    req = urllib.request.Request(
        url, headers={"Accept": "application/x-chess-pgn"}
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            pgn_text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return []

    games = []
    fh    = io.StringIO(pgn_text)
    while True:
        g = chess.pgn.read_game(fh)
        if g is None:
            break
        games.append(g)
    return games


# -- Per-game analysis ---------------------------------------------------------

def analyze_game(game, predictor, player_color, actual_elo):
    """Run the model on every move by player_color. Returns None if < 5 moves."""
    board     = game.board()
    pred_elos = []
    best_tiers= []
    prev_feat = compute_board_features(board)

    for ply, move in enumerate(game.mainline_moves()):
        if ply >= MAX_MOVES_GAME * 2:
            break

        is_our_move = (board.turn == player_color)
        fen_before  = board.fen()
        board.push(move)
        feat_b    = compute_board_features(board)
        prev_feat = feat_b

        if not is_our_move:
            continue

        probs     = predictor.predict(chess.Board(fen_before), move, ply)
        pred_elo  = round(sum(t * p for t, p in probs.items()))
        best_tier = max(probs, key=probs.get)
        pred_elos.append(pred_elo)
        best_tiers.append(best_tier)

    if len(pred_elos) < 5:
        return None

    actual_class = rating_to_class(actual_elo)
    expected_elo = round(sum(pred_elos) / len(pred_elos))
    mode_elo     = Counter(best_tiers).most_common(1)[0][0]
    exp_class    = rating_to_class(expected_elo)
    mode_class   = rating_to_class(mode_elo)

    return {
        "actual_elo":     actual_elo,
        "actual_class":   actual_class,
        "expected_elo":   expected_elo,
        "expected_class": exp_class,
        "mode_elo":       mode_elo,
        "mode_class":     mode_class,
        "n_moves":        len(pred_elos),
        "exp_tier_err":   abs(exp_class  - actual_class),
        "mode_tier_err":  abs(mode_class - actual_class),
    }


# -- Main ----------------------------------------------------------------------

def evaluate(games_per_tier=30, out_path="eval_results.json"):
    print(f"Loading model from {MODEL_PATH} ...")
    predictor = RatingPredictor(MODEL_PATH)
    print("Model ready.\n")

    tier_users = extract_users_from_pgns(PGN_DIR, min_per_tier=games_per_tier)
    if not tier_users:
        sys.exit(f"No PGN files found in {PGN_DIR}. Run download_pgns.py first.")

    tier_results = defaultdict(list)
    tiers_done   = 0
    t_start      = time.time()

    for tier in RATING_TIERS:
        lo, hi  = _tier_window(tier)
        users   = tier_users.get(tier, [])
        if not users:
            print(f"[{tier:4d}]  no users in local PGNs -- skipping.")
            tiers_done += 1
            continue

        random.shuffle(users)
        games_collected = 0
        users_tried     = 0

        for username in users:
            if games_collected >= games_per_tier:
                break
            users_tried += 1
            time.sleep(0.4)

            raw_games = lichess_get_pgn(username, max_games=20)
            for game in raw_games:
                if games_collected >= games_per_tier:
                    break
                for color, name_key, elo_key in [
                    (chess.WHITE, "White", "WhiteElo"),
                    (chess.BLACK, "Black", "BlackElo"),
                ]:
                    try:
                        elo = int(game.headers.get(elo_key, "0"))
                    except ValueError:
                        continue
                    player = game.headers.get(name_key, "")
                    if player.lower() != username.lower():
                        continue
                    if not (lo <= elo <= hi):
                        continue
                    result = analyze_game(game, predictor, color, elo)
                    if result:
                        tier_results[tier].append(result)
                        games_collected += 1
                    break

        n       = len(tier_results[tier])
        tiers_done += 1
        elapsed = time.time() - t_start
        eta     = (elapsed / tiers_done) * (len(RATING_TIERS) - tiers_done)
        print(f"[{tier:4d}]  {n:2d}/{games_per_tier} games  "
              f"({users_tried} users tried)  "
              f"ETA {eta/60:.1f} min", flush=True)

    close_engine()

    # -- Results table ---------------------------------------------------------
    print("\n" + "=" * 90)
    print(f"  {'Tier':>5}  {'N':>3}  "
          f"{'Exp exact':>9}  {'Exp +/-1':>8}  {'Exp +/-2':>8}  "
          f"{'Mode exact':>10}  {'Mode +/-1':>9}  {'Mode +/-2':>9}  "
          f"{'Mean pred':>9}  {'Mean act':>8}")
    print("-" * 90)

    all_results = []
    for tier in RATING_TIERS:
        rs = tier_results[tier]
        if not rs:
            print(f"  {tier:5d}  {'--':>3}")
            continue
        all_results.extend(rs)
        n          = len(rs)
        exp_exact  = sum(1 for r in rs if r["exp_tier_err"]  == 0) / n
        exp_w1     = sum(1 for r in rs if r["exp_tier_err"]  <= 1) / n
        exp_w2     = sum(1 for r in rs if r["exp_tier_err"]  <= 2) / n
        mode_exact = sum(1 for r in rs if r["mode_tier_err"] == 0) / n
        mode_w1    = sum(1 for r in rs if r["mode_tier_err"] <= 1) / n
        mode_w2    = sum(1 for r in rs if r["mode_tier_err"] <= 2) / n
        mean_pred  = sum(r["expected_elo"] for r in rs) / n
        mean_act   = sum(r["actual_elo"]   for r in rs) / n
        print(f"  {tier:5d}  {n:3d}  "
              f"{exp_exact:9.1%}  {exp_w1:8.1%}  {exp_w2:8.1%}  "
              f"{mode_exact:10.1%}  {mode_w1:9.1%}  {mode_w2:9.1%}  "
              f"{mean_pred:9.0f}  {mean_act:8.0f}")

    print("=" * 90)

    if all_results:
        n = len(all_results)
        covered = sum(1 for t in RATING_TIERS if tier_results[t])
        print(f"\nOverall ({n} games across {covered} tiers):")
        for label, elo_key, err_key in [
            ("Expected", "expected_elo", "exp_tier_err"),
            ("Mode",     "mode_elo",     "mode_tier_err"),
        ]:
            exact = sum(1 for r in all_results if r[err_key] == 0) / n
            w1    = sum(1 for r in all_results if r[err_key] <= 1) / n
            w2    = sum(1 for r in all_results if r[err_key] <= 2) / n
            mae   = sum(abs(r[elo_key] - r["actual_elo"]) for r in all_results) / n
            print(f"  {label:8s}: exact={exact:.1%}  "
                  f"+/-100={w1:.1%}  +/-200={w2:.1%}  MAE={mae:.0f} Elo")

    with open(out_path, "w") as f:
        json.dump({
            "config":   {"games_per_tier": games_per_tier, "tiers": RATING_TIERS},
            "per_tier": {str(t): tier_results[t] for t in RATING_TIERS},
        }, f, indent=2)
    print(f"\nRaw results saved to {out_path}")
    print(f"Total time: {(time.time() - t_start) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate chess rating model on held-out Lichess games."
    )
    ap.add_argument("--games-per-tier", type=int, default=30,
                    help="Target games per rating tier (default: 30)")
    ap.add_argument("--out", default="eval_results.json",
                    help="Output JSON path (default: eval_results.json)")
    args = ap.parse_args()
    evaluate(args.games_per_tier, args.out)


if __name__ == "__main__":
    main()