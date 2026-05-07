"""
debug.py
--------
Checks that PGN files are valid and Stockfish is accessible.

Usage:
    python debug.py
"""

import os
import re
import sys
from pathlib import Path

import chess
import chess.pgn
import chess.engine
import io

from config import PGN_DIR, STOCKFISH_PATH

SAMPLE_GAMES = 5   # how many games to inspect per PGN file
SAMPLE_MOVES = 3   # how many moves to run through Stockfish per game

# ── Colours ───────────────────────────────────────────────────────────────────

OK   = "\033[92m[OK]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
WARN = "\033[93m[WARN]\033[0m"
INFO = "\033[94m[INFO]\033[0m"

def ok(msg):   print(f"  {OK}   {msg}")
def fail(msg): print(f"  {FAIL} {msg}")
def warn(msg): print(f"  {WARN} {msg}")
def info(msg): print(f"  {INFO} {msg}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. Stockfish
# ─────────────────────────────────────────────────────────────────────────────

def check_stockfish() -> chess.engine.SimpleEngine | None:
    print("\n── Stockfish ────────────────────────────────────────────")
    info(f"STOCKFISH_PATH = {STOCKFISH_PATH!r}")

    if not os.path.isfile(STOCKFISH_PATH) and not any(
        os.path.isfile(os.path.join(d, STOCKFISH_PATH))
        for d in os.environ.get("PATH", "").split(os.pathsep)
    ):
        # Try shutil.which as a fallback
        import shutil
        resolved = shutil.which(STOCKFISH_PATH)
        if resolved:
            info(f"Resolved via PATH: {resolved}")
        else:
            fail(f"Cannot find Stockfish binary at {STOCKFISH_PATH!r}")
            fail("Set STOCKFISH_PATH env var or edit config.py")
            return None

    try:
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        name = engine.id.get("name", "unknown")
        ok(f"Stockfish started: {name}")
    except Exception as e:
        fail(f"Failed to start Stockfish: {e}")
        return None

    # Quick eval sanity-check on the starting position
    try:
        board = chess.Board()
        info_result = engine.analyse(board, chess.engine.Limit(depth=5))
        score = info_result["score"].white()
        ok(f"Depth-5 eval on starting position: {score}")
    except Exception as e:
        fail(f"Stockfish analysis failed: {e}")
        engine.quit()
        return None

    return engine


# ─────────────────────────────────────────────────────────────────────────────
# 2. PGN files
# ─────────────────────────────────────────────────────────────────────────────

def check_pgn_files(engine: chess.engine.SimpleEngine | None):
    print("\n── PGN files ────────────────────────────────────────────")
    pgn_files = sorted(Path(PGN_DIR).glob("*.pgn"))

    if not pgn_files:
        fail(f"No .pgn files found in {PGN_DIR!r}")
        return

    ok(f"Found {len(pgn_files)} PGN file(s): {[f.name for f in pgn_files]}")

    for pgn_path in pgn_files:
        print(f"\n  ── {pgn_path.name} ({pgn_path.stat().st_size / 1e6:.1f} MB)")
        _check_one_pgn(pgn_path, engine)


def _check_one_pgn(pgn_path: Path, engine: chess.engine.SimpleEngine | None):
    games_read    = 0
    games_no_moves = 0
    games_with_moves = 0
    header_only_text = []   # collect a raw snippet if we see header-only games

    with open(pgn_path, encoding="utf-8", errors="replace") as fh:
        # Peek at the raw bytes to spot header-only entries
        raw_head = fh.read(4000)
        fh.seek(0)

        # Count how many "\n\n" separated blocks start with "[" vs move text
        blocks = re.split(r"\n\n+", raw_head)
        header_blocks = sum(1 for b in blocks if b.strip().startswith("["))
        move_blocks   = sum(1 for b in blocks if b.strip() and not b.strip().startswith("["))
        info(f"First 4 KB: {len(blocks)} blocks — "
             f"{header_blocks} header-only, {move_blocks} move-text blocks")

        if move_blocks == 0 and header_blocks > 0:
            fail("LOOKS LIKE BROKEN PGN: only header blocks found in first 4 KB.")
            fail("This is the sign of the _stream_games split bug in download_pgns.py.")
            fail("Delete this file and re-run download_pgns.py with the fixed version.")
            # Print first two blocks so the user can see
            for i, blk in enumerate(blocks[:2]):
                print(f"    Block {i}: {blk[:120]!r}")
            return

        # Read up to SAMPLE_GAMES games properly
        while games_read < SAMPLE_GAMES:
            try:
                game = chess.pgn.read_game(fh)
            except Exception as e:
                fail(f"chess.pgn.read_game raised: {e}")
                break
            if game is None:
                break

            games_read += 1
            moves = list(game.mainline_moves())
            wr = game.headers.get("WhiteElo", "?")
            br = game.headers.get("BlackElo", "?")
            tc = game.headers.get("TimeControl", "?")

            if not moves:
                games_no_moves += 1
                warn(f"Game {games_read}: 0 moves  "
                     f"(WhiteElo={wr} BlackElo={br} TC={tc})")
                # Print raw text for inspection
                sio = io.StringIO()
                game.accept(chess.pgn.FileExporter(sio))
                raw = sio.getvalue()
                print(f"    Raw PGN snippet: {raw[:300]!r}")
            else:
                games_with_moves += 1
                ok(f"Game {games_read}: {len(moves)} moves  "
                   f"(WhiteElo={wr} BlackElo={br} TC={tc})")

                # Optionally run Stockfish on the first few positions
                if engine:
                    _spot_check_stockfish(game, moves, engine, games_read)

    if games_read == 0:
        fail("Could not read any games from the file (empty or corrupt?)")
        return

    print()
    info(f"Sampled {games_read} game(s): "
         f"{games_with_moves} with moves, {games_no_moves} with 0 moves")

    if games_no_moves == games_read:
        fail("ALL sampled games have 0 moves — file is broken.")
    elif games_no_moves > 0:
        warn(f"{games_no_moves}/{games_read} games had 0 moves.")
    else:
        ok("All sampled games have move text.")


def _spot_check_stockfish(
    game: chess.pgn.Game,
    moves: list,
    engine: chess.engine.SimpleEngine,
    game_idx: int,
):
    board = game.board()
    for i, move in enumerate(moves[:SAMPLE_MOVES]):
        try:
            result = engine.analyse(board, chess.engine.Limit(depth=5))
            score  = result["score"].white()
            ok(f"  Stockfish ok — game {game_idx} move {i+1}: {board.san(move):6s}  eval={score}")
        except Exception as e:
            fail(f"  Stockfish failed on game {game_idx} move {i+1}: {e}")
        board.push(move)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Chess Rating Predictor – Debug Check")
    print("=" * 60)

    engine = check_stockfish()
    check_pgn_files(engine)

    if engine:
        engine.quit()

    print("\n" + "=" * 60)
    print("  Done.")
    print("=" * 60)


if __name__ == "__main__":
    main()