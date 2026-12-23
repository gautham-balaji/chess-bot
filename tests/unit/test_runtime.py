"""The hosted app runs without TensorFlow. It has to play the same chess."""
from __future__ import annotations

import json
import subprocess
import sys

import chess
import numpy as np
import pytest

import runtime
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.skipif(
    runtime.RUNTIME != "tensorflow", reason="compares ONNX with TensorFlow"
)

FENS = [
    chess.STARTING_FEN,
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1bn2/3p4/3P4/2N1BN2/PP2BPPP/R2Q1RK1 w - - 0 11",
    "8/5pk1/6p1/8/3K4/6P1/5P2/8 w - - 0 1",
]


@pytest.fixture(scope="module")
def onnx_model():
    return runtime.OnnxModel()


def planes(engine_mod, fen):
    return engine_mod.board_to_planes(chess.Board(fen))


def test_scores_match(engine_mod, onnx_model):
    batch = np.array([planes(engine_mod, fen) for fen in FENS])
    ours = onnx_model.predict(batch)
    theirs = engine_mod.cnn_model.predict(batch, verbose=0)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, atol=0.05)


def test_saliency_matches(engine_mod, onnx_model):
    for fen in FENS:
        board = planes(engine_mod, fen)
        theirs = runtime.saliency(engine_mod.cnn_model, board)
        np.testing.assert_allclose(
            runtime.saliency(onnx_model, board), theirs, atol=1e-3 * theirs.max()
        )


def test_model_card_is_current(engine_mod, onnx_model):
    assert onnx_model.describe() == runtime.describe(engine_mod.cnn_model)
    ridge = onnx_model.card["ridge"]
    assert ridge["coef"] == list(engine_mod.weight_model.coef_)
    assert ridge["intercept"] == engine_mod.weight_model.intercept_


def test_the_app_runs_and_agrees_without_tensorflow(engine_mod):
    script = (
        "import sys, json, chess\n"
        "sys.modules['tensorflow'] = None\n"
        "import engine\n"
        "print(json.dumps([engine.engine_move(chess.Board(f))[0].uci() for f in json.loads(sys.argv[1])]))"
    )
    out = subprocess.run(
        [sys.executable, "-c", script, json.dumps(FENS)],
        cwd=REPO_ROOT,
        env={**__import__("os").environ, "CHESS_BOT_RUNTIME": "onnx"},
        capture_output=True,
        text=True,
        check=True,
    )
    theirs = [engine_mod.engine_move(chess.Board(fen))[0].uci() for fen in FENS]
    assert json.loads(out.stdout.splitlines()[-1]) == theirs
