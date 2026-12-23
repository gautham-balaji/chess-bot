"""The capture check: does a move give a piece away, win one, or run into mate?"""
from __future__ import annotations

import chess
import pytest


@pytest.mark.parametrize(
    "fen,uci,swing",
    [
        # The game in the old screenshot: the queen steps next to a pawn.
        ("4k3/8/8/8/3q4/8/2P5/4K3 b - - 0 1", "d4d3", -9),
        # A pawn guarded by another pawn costs the knight for the pawn.
        ("4k3/3p4/4p3/8/5N2/8/8/4K3 w - - 0 1", "f4e6", -2),
        # The same pawn with no guard is free.
        ("4k3/8/4p3/8/5N2/8/8/4K3 w - - 0 1", "f4e6", 1),
        # A fair trade of rooks.
        ("r3k3/8/8/8/8/8/8/R3K2R w - - 0 1", "a1a8", 5),
        ("r2rk3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a8", 0),
        # Walking away from an attacked piece leaves it behind.
        ("4k3/8/8/3p4/4N3/8/7P/4K3 w - - 0 1", "h2h3", -3),
        # En passant takes a pawn that is not on the target square.
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", 1),
        # Mate, both ways.
        ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8", 100),
        ("rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2", "g2g4", -100),
    ],
)
def test_swing(engine_mod, fen, uci, swing):
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    assert move in board.legal_moves
    assert engine_mod.exchange_swing(board, move) == swing
    assert board.fen() == fen, "the board must be left as it was"


def test_both_colours_are_judged_alike(engine_mod, sample_fens):
    for entry in sample_fens:
        board = chess.Board(entry["fen"])
        for move in board.legal_moves:
            flipped = chess.Move(
                chess.square_mirror(move.from_square),
                chess.square_mirror(move.to_square),
                move.promotion,
            )
            assert engine_mod.exchange_swing(board, move) == engine_mod.exchange_swing(
                board.mirror(), flipped
            )


def test_the_engine_no_longer_gives_its_queen_away(engine_mod):
    fen = "rnb1kbnr/pppp1ppp/8/4p1q1/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 3"
    move, _, top = engine_mod.engine_move(chess.Board(fen))
    assert top[0]["swing"] > -3, move.uci()


def test_the_engine_does_not_give_a_knight_for_a_pawn(engine_mod):
    # 1.d4 d5 2.Nc3 Bg4: the hosted app suggested 3.Nxd5 here.
    fen = "rn1qkbnr/ppp1pppp/8/3p4/3P2b1/2N5/PPP1PPPP/R1BQKBNR w KQkq - 2 3"
    move, _, top = engine_mod.engine_move(chess.Board(fen))
    assert move.uci() != "c3d5"
    assert all(entry["swing"] > -2 for entry in top)


def test_the_engine_takes_a_mate_in_one(engine_mod, tactical_board):
    move, reasons, _ = engine_mod.engine_move(tactical_board)
    assert move.uci() == "a1a8"
    assert "ends the game with checkmate" in reasons


def test_reasons_say_what_the_captures_cost(engine_mod):
    board = chess.Board("4k3/8/8/8/3q4/8/2P5/4K3 b - - 0 1")
    move = chess.Move.from_uci("d4d3")
    info = {"swing": engine_mod.exchange_swing(board, move)}
    assert "leaves 9 points of material to be taken" in engine_mod.explain_move(board, move, info)
