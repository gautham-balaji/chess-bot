"""Pick positions from real games that no part of the project has used.

    python -m evaluation.build_real_games_suite path/to/games.csv
    python -m evaluation.build_real_games_suite path/to/games.csv --openings

The network was trained on positions from the same Lichess file, almost all at
ply 20 and none later, so this takes one position per game from ply 24 onwards.
`--openings` takes plies 2 to 19 instead: the moves a visitor sees first.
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


def category(board, openings):
    if openings:
        return "opening"
    pieces = len(board.piece_map())
    return "middlegame" if pieces > 14 else "endgame"


def main(path, openings=False):
    name = "real_openings" if openings else "real_games"
    first, last = (2, 19) if openings else (24, 89)
    rng = random.Random(SEED)
    with open(path, encoding="utf-8") as f:
        games = [row for row in csv.DictReader(f) if int(row["turns"]) >= 30]
    rng.shuffle(games)

    used = {
        " ".join(p["fen"].split()[:2])
        for used_name in ("phase0_52.json", "extended.json")
        for p in json.loads((HERE / used_name).read_text(encoding="utf-8"))["positions"]
    }
    positions = []
    for game in games:
        moves = game["moves"].split()
        ply = rng.randint(first, min(len(moves) - 1, last))
        board = chess.Board()
        for san in moves[:ply]:
            board.push_san(san)
        key = " ".join(board.fen().split()[:2])
        if board.is_game_over() or key in used:
            continue
        used.add(key)
        positions.append({
            "id": f"{'RO' if openings else 'RG'}{len(positions) + 1:03d}",
            "category": category(board, openings),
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
        "name": name,
        "description": "One position each from real Lichess games, "
                       + ("at plies 2 to 19" if openings else "at ply 24 or later"),
        "generated_by": "evaluation/build_real_games_suite.py",
        "seed": SEED,
        "count": len(positions),
        "category_counts": dict(Counter(p["category"] for p in positions)),
        "side_to_move_counts": dict(Counter(p["side_to_move"] for p in positions)),
        "positions": positions,
    }
    out = HERE / f"{name}.json"
    out.write_text(json.dumps(suite, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(positions)} positions to {out}")


if __name__ == "__main__":
    main(sys.argv[1], "--openings" in sys.argv)
