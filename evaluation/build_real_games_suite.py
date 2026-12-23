"""Pick positions from real games that no part of the project has used.

    python -m evaluation.build_real_games_suite path/to/games.csv

The network was trained on positions from the same Lichess file, almost all at
ply 20 and none later, so this takes one position per game from ply 24 onwards.
The seed is fixed: the same file always gives the same suite.
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import chess

COUNT, SEED = 200, 20261223
HERE = Path(__file__).parent / "positions"


def category(board):
    pieces = len(board.piece_map())
    return "middlegame" if pieces > 14 else "endgame"


def main(path):
    rng = random.Random(SEED)
    with open(path, encoding="utf-8") as f:
        games = [row for row in csv.DictReader(f) if int(row["turns"]) >= 30]
    rng.shuffle(games)

    used = {
        " ".join(p["fen"].split()[:2])
        for name in ("phase0_52.json", "extended.json")
        for p in json.loads((HERE / name).read_text(encoding="utf-8"))["positions"]
    }
    positions = []
    for game in games:
        moves = game["moves"].split()
        ply = rng.randint(24, min(len(moves), 90) - 1)
        board = chess.Board()
        for san in moves[:ply]:
            board.push_san(san)
        key = " ".join(board.fen().split()[:2])
        if board.is_game_over() or key in used:
            continue
        used.add(key)
        positions.append({
            "id": f"RG{len(positions) + 1:03d}",
            "category": category(board),
            "description": f"Lichess game {game['id']} after {ply} plies",
            "source": "Lichess games.csv",
            "provenance": f"game {game['id']}, ply {ply}",
            "fen": board.fen(),
            "side_to_move": "white" if board.turn else "black",
            "legal_move_count": board.legal_moves.count(),
            "is_check": board.is_check(),
            "fullmove_number": board.fullmove_number,
            "piece_count": len(board.piece_map()),
        })
        if len(positions) == COUNT:
            break
    suite = {
        "schema_version": 1,
        "name": "real_games",
        "description": "One position each from real Lichess games, at ply 24 or later",
        "generated_by": "evaluation/build_real_games_suite.py",
        "seed": SEED,
        "count": len(positions),
        "category_counts": dict(Counter(p["category"] for p in positions)),
        "side_to_move_counts": dict(Counter(p["side_to_move"] for p in positions)),
        "positions": positions,
    }
    out = HERE / "real_games.json"
    out.write_text(json.dumps(suite, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(positions)} positions to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
