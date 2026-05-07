"""
download_pgns.py
----------------
Downloads and pre-filters Lichess monthly PGN dumps for rapid games.

Lichess bulk files live at:
  https://database.lichess.org/standard/lichess_db_standard_rated_YYYY-MM.pgn.zst

Each file is zstandard-compressed.  We stream-decompress and write only the
rapid-time-control games to local PGN files so that later stages don't have to
handle multi-GB raw archives.

Usage:
    python download_pgns.py --months 2024-01 2024-02 2024-03
    python download_pgns.py --months 2024-01 --max-games 50000
"""

import argparse
import os
import re
import sys
import urllib.request
from pathlib import Path

try:
    import zstandard as zstd
except ImportError:
    sys.exit("Install zstandard:  pip install zstandard")

from config import DATA_DIR, PGN_DIR, MAX_GAMES

BASE_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"

# ── helpers ──────────────────────────────────────────────────────────────────

def _is_rapid(headers: dict) -> bool:
    tc = headers.get("TimeControl", "")
    # Lichess rapid = 600, 600+0, 900+10, etc. (base time 8–25 min)
    # Format: "initial+increment" seconds, or "-" for correspondence
    m = re.match(r"^(\d+)\+(\d+)$", tc)
    if not m:
        return False
    initial = int(m.group(1))
    increment = int(m.group(2))
    estimated = initial + 40 * increment   # ~40 moves
    return 480 <= estimated <= 1500        # 8 min – 25 min

def _has_ratings(headers: dict) -> bool:
    try:
        int(headers["WhiteElo"])
        int(headers["BlackElo"])
        return True
    except (KeyError, ValueError):
        return False

def _stream_games(zst_path: Path):
    """
    Yield complete PGN text (headers block + moves block) for each game.

    BUG FIX: The original code split the buffer on every "\n\n", which is
    too coarse.  A Lichess PGN game has the structure:

        [Header1 "..."]        ← header block
        [Header2 "..."]
        ...

        1. e4 e5 2. Nf3 ...    ← moves block (one or more lines + result)

    Both the header-to-moves boundary AND the between-game boundary are
    "\n\n".  Splitting naively on "\n\n" therefore yields alternating
    header-only and moves-only chunks rather than complete games.

    The fix: after each split, check whether the chunk starts with "[" to
    decide if it is a header block.  Pair each header block with the
    immediately following moves block before yielding.
    """
    dctx = zstd.ZstdDecompressor()
    with open(zst_path, "rb") as fh:
        stream = dctx.stream_reader(fh)
        buffer = ""
        pending_headers: str | None = None   # header block waiting for its moves

        for raw_chunk in iter(lambda: stream.read(1 << 20), b""):
            buffer += raw_chunk.decode("utf-8", errors="replace")

            while "\n\n" in buffer:
                section, buffer = buffer.split("\n\n", 1)
                section = section.strip()
                if not section:
                    continue

                if section.startswith("["):
                    # ── Header block ──────────────────────────────────────
                    # If we already had headers pending, the previous game
                    # had no moves section (shouldn't happen in Lichess
                    # exports, but be defensive).
                    pending_headers = section
                else:
                    # ── Moves block ───────────────────────────────────────
                    if pending_headers is not None:
                        yield pending_headers + "\n\n" + section
                        pending_headers = None
                    # else: orphaned moves section with no preceding headers – skip

        # Drain any remaining text in the buffer after the last chunk
        if buffer.strip():
            section = buffer.strip()
            if pending_headers is not None and not section.startswith("["):
                yield pending_headers + "\n\n" + section


def _parse_headers(game_text: str) -> dict:
    headers = {}
    for line in game_text.splitlines():
        m = re.match(r'^\[(\w+)\s+"(.*)"\]$', line)
        if m:
            headers[m.group(1)] = m.group(2)
    return headers

# ── main ─────────────────────────────────────────────────────────────────────

def download_and_filter(month: str, max_games: int | None = None):
    os.makedirs(PGN_DIR, exist_ok=True)
    zst_path  = Path(DATA_DIR) / f"lichess_{month}.pgn.zst"
    pgn_out   = Path(PGN_DIR)  / f"rapid_{month}.pgn"

    if pgn_out.exists():
        print(f"[{month}] PGN already exists – skipping download.")
        return

    # ── Download ──────────────────────────────────────────────────────────
    url = BASE_URL.format(month=month)
    if not zst_path.exists():
        print(f"[{month}] Downloading {url} …")
        def _progress(block_num, block_size, total):
            done = block_num * block_size
            if total > 0:
                pct = done / total * 100
                print(f"\r  {pct:.1f}%  ({done >> 20} MB / {total >> 20} MB)",
                      end="", flush=True)
        urllib.request.urlretrieve(url, zst_path, reporthook=_progress)
        print()
    else:
        print(f"[{month}] Archive already on disk, skipping download.")

    # ── Filter & write ────────────────────────────────────────────────────
    print(f"[{month}] Filtering rapid games → {pgn_out} …")
    written = 0
    scanned = 0
    with open(pgn_out, "w", encoding="utf-8") as out:
        for game_text in _stream_games(zst_path):
            scanned += 1
            if scanned % 50_000 == 0:
                print(f"  scanned {scanned:,}  kept {written:,}", flush=True)
            headers = _parse_headers(game_text)
            if _is_rapid(headers) and _has_ratings(headers):
                out.write(game_text + "\n\n\n")
                written += 1
                if max_games and written >= max_games:
                    break

    print(f"[{month}] Done – kept {written:,} / {scanned:,} games.")
    # Remove the large archive to save disk space
    zst_path.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description="Download Lichess rapid PGNs")
    ap.add_argument(
        "--months", nargs="+", required=True,
        metavar="YYYY-MM",
        help="One or more months to download, e.g. 2024-01 2024-02",
    )
    ap.add_argument(
        "--max-games", type=int, default=None,
        help="Stop after this many rapid games per month (default: all)",
    )
    args = ap.parse_args()

    for month in args.months:
        if not re.match(r"^\d{4}-\d{2}$", month):
            print(f"Bad month format '{month}', expected YYYY-MM – skipping.")
            continue
        download_and_filter(month, max_games=args.max_games)


if __name__ == "__main__":
    main()