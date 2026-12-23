import os

# Must be set BEFORE TensorFlow is imported (which happens via `engine` below),
# otherwise it has no effect.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # keep TF logs off the console

from flask import Flask, request, jsonify, render_template, session
import chess
import numpy as np

import config
import runtime

app = Flask(__name__)

# The session cookie holds the visitor's own moves and nothing private, and every
# move in it is checked again before it is replayed. So this key only has to stay
# the same between requests; set SECRET_KEY on the host to use your own.
app.secret_key = os.environ.get("SECRET_KEY", "explainmate-moves-only")
app.config.update(SESSION_COOKIE_NAME="game", SESSION_COOKIE_SAMESITE="Lax")

from engine import engine_move, position_metrics, explain_move, cnn_model, board_to_planes
from engine import material_balance, space_control, center_control

PIECE_NAMES = {
    chess.PAWN: 'P', chess.KNIGHT: 'N', chess.BISHOP: 'B',
    chess.ROOK: 'R', chess.QUEEN: 'Q', chess.KING: 'K'
}


def board_to_san(b, move):
    try:
        return b.san(move)
    except Exception:
        return move.uci()


class Game:
    """One visitor's game, rebuilt from the moves in their cookie.

    Nothing is kept on the server between requests, so visitors never share a
    board and any copy of the app can answer any request.
    """

    def __init__(self, moves=()):
        self.board = chess.Board()
        self.move_history = []       # SAN strings
        self.captured_white = []     # white's pieces that were taken
        self.captured_black = []     # black's pieces that were taken
        for uci in moves:
            move = chess.Move.from_uci(uci)
            if move not in self.board.legal_moves:
                raise ValueError(f"Illegal move in saved game: {uci}")
            self.play(move)

    @classmethod
    def load(cls):
        try:
            return cls(session.get("moves", "").split())
        except ValueError:
            return cls()

    def save(self):
        session["moves"] = " ".join(m.uci() for m in self.board.move_stack)

    def play(self, move):
        """Make a move and return it as SAN."""
        self._record_capture(move)
        san = board_to_san(self.board, move)
        self.board.push(move)
        self.move_history.append(san)
        return san

    def _record_capture(self, move):
        b = self.board
        if not b.is_capture(move):
            return
        target_sq = move.to_square
        # en passant: captured pawn is not on to_square
        if b.is_en_passant(move):
            ep_rank = 4 if b.turn == chess.WHITE else 3
            target_sq = chess.square(chess.square_file(move.to_square), ep_rank)
        piece = b.piece_at(target_sq)
        if piece:
            white = piece.color == chess.WHITE
            code = ('w' if white else 'b') + PIECE_NAMES[piece.piece_type]
            (self.captured_white if white else self.captured_black).append(code)

    def averages(self):
        """Mean material, space and centre over every position reached so far."""
        replay = chess.Board()
        rows = []
        for move in self.board.move_stack:
            replay.push(move)
            rows.append((material_balance(replay), space_control(replay), center_control(replay)))
        if not rows:
            return 0.0, 0.0, 0.0
        return tuple(round(sum(column) / len(rows), 2) for column in zip(*rows))


def get_state(game):
    board = game.board
    metrics = position_metrics(board) if not board.is_game_over() else {}

    pieces = {}
    for sq, piece in board.piece_map().items():
        name  = chess.square_name(sq)
        color = 'w' if piece.color == chess.WHITE else 'b'
        pieces[name] = color + PIECE_NAMES[piece.piece_type]

    legal_map = {}
    for mv in board.legal_moves:
        frm = chess.square_name(mv.from_square)
        to  = chess.square_name(mv.to_square)
        legal_map.setdefault(frm, []).append(to)

    game_over = board.is_game_over()
    result = None
    if game_over:
        outcome = board.outcome()
        result = {
            "result": board.result(),
            "reason": outcome.termination.name.replace("_", " ").title() if outcome else ""
        }

    return {
        "fen":            board.fen(),
        "pieces":         pieces,
        "legal_map":      legal_map,
        "turn":           "white" if board.turn == chess.WHITE else "black",
        "move_history":   game.move_history,
        "metrics":        metrics,
        "game_over":      game_over,
        "result":         result,
        "captured_white": game.captured_white,
        "captured_black": game.captured_black,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/state")
def state():
    return jsonify(get_state(Game.load()))


@app.route("/move", methods=["POST"])
def make_move():
    game = Game.load()
    board = game.board
    # C10 fix: `request.json` RAISES on a non-JSON content-type (Flask >= 2.1
    # turns that into 415 + an HTML body) and on a malformed JSON body (400 +
    # HTML), both BEFORE the `or {}` guard and before the handler's own
    # validation. That made /move the one endpoint that did not honour the
    # "errors are 400 + {'error': ...} JSON" contract every other path returns.
    #
    # get_json(silent=True) returns None instead of raising, so a bad body falls
    # through to the same "Invalid UCI" rejection as any other unusable input.
    # A valid JSON body that is not an object (e.g. `[]` or `"x"`) has no .get,
    # so it is coerced to {} for the same reason.
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    uci  = str(data.get("uci") or "").strip()

    if board.is_game_over():
        return jsonify({"error": "Game is over"}), 400

    try:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            return jsonify({"error": f"Illegal move: {uci}"}), 400
    except Exception:
        return jsonify({"error": f"Invalid UCI: {uci}"}), 400

    san = game.play(move)
    game.save()

    player_from = chess.square_name(move.from_square)
    player_to   = chess.square_name(move.to_square)

    return jsonify({
        "player_move": {"uci": uci, "san": san, "from": player_from, "to": player_to},
        **get_state(game),
    })


@app.route("/engine_move", methods=["POST"])
def do_engine_move():
    game = Game.load()
    board = game.board

    if board.is_game_over():
        return jsonify({"error": "Game is over"}), 400
    if board.turn == chess.WHITE:
        return jsonify({"error": "Not engine's turn"}), 400

    try:
        eng_move, explanation, top3 = engine_move(board)
        if not eng_move or eng_move not in board.legal_moves:
            return jsonify({"error": "Engine has no legal moves"}), 400

        eng_san  = game.play(eng_move)
        game.save()
        eng_from = chess.square_name(eng_move.from_square)
        eng_to   = chess.square_name(eng_move.to_square)

        # Compute top moves for WHITE's next turn (board is now White's turn)
        top_moves_out = []
        if not board.is_game_over():
            try:
                _, _, white_top3 = engine_move(board)
                for m in white_top3:
                    mv = m["move"]
                    try:
                        mv_san = board.san(mv) if mv in board.legal_moves else mv.uci()
                    except Exception:
                        mv_san = mv.uci()
                    try:
                        reasons = explain_move(board, mv, m)
                    except Exception:
                        reasons = []
                    top_moves_out.append({
                        "uci":      mv.uci(),
                        "san":      mv_san,
                        "score":    round(float(m["score"]), 3),
                        "cnn_cp":   round(float(m["cnn_cp"]), 1),
                        "material": m["material"],
                        "space":    m["space"],
                        "reasons":  reasons,
                    })
            except Exception:
                pass

        return jsonify({
            "engine": {
                "uci":         eng_move.uci(),
                "san":         eng_san,
                "from":        eng_from,
                "to":          eng_to,
                "explanation": explanation,
                "top_moves":   top_moves_out,
            },
            **get_state(game),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analyse", methods=["POST"])
def analyse():
    board = Game.load().board
    if board.is_game_over():
        return jsonify({"error": "Game is over"}), 400
    try:
        _, _, top3 = engine_move(board)
        metrics    = position_metrics(board)
        top_moves_out = []
        for m in top3:
            mv = m["move"]
            try:
                mv_san = board.san(mv) if mv in board.legal_moves else mv.uci()
            except Exception:
                mv_san = mv.uci()
            try:
                reasons = explain_move(board, mv, m)
            except Exception:
                reasons = []
            top_moves_out.append({
                "uci":      mv.uci(),
                "san":      mv_san,
                "score":    round(float(m["score"]), 3),
                "cnn_cp":   round(float(m["cnn_cp"]), 1),
                "material": m["material"],
                "space":    m["space"],
                "reasons":  reasons,
            })
        return jsonify({"top_moves": top_moves_out, "metrics": metrics})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/forfeit", methods=["POST"])
def forfeit():
    """Player resigns — frontend will call /game_stats after this."""
    state = get_state(Game.load())
    state["game_over"] = True
    state["result"]    = {"result": "0-1", "reason": "Resignation"}
    return jsonify({"forfeited": True, **state})


@app.route("/game_stats", methods=["POST"])
def game_stats():
    """
    Compute end-of-game statistics and a saliency map using
    Integrated Gradients on the final board position.
    """
    game = Game.load()

    total_moves   = len(game.move_history)
    white_moves   = game.move_history[0::2]
    black_moves   = game.move_history[1::2]
    avg_material, avg_space, avg_center = game.averages()

    # ── Integrated Gradients saliency map ─────────────────────────────────────
    # Use current board position (end of game)
    try:
        saliency = runtime.saliency(cnn_model, board_to_planes(game.board))   # (8,8)

        # Normalise 0→1
        s_min, s_max = saliency.min(), saliency.max()
        if s_max > s_min:
            saliency = (saliency - s_min) / (s_max - s_min)
        else:
            saliency = np.zeros_like(saliency)

        # Convert to list-of-lists (rank 8 first = row 0 = rank 8 visually)
        saliency_list = saliency.tolist()

    except Exception as e:
        saliency_list = None
        print(f"Saliency error: {e}")

    return jsonify({
        "total_moves":      total_moves,
        "white_moves":      len(white_moves),
        "black_moves":      len(black_moves),
        "captured_white":   game.captured_white,
        "captured_black":   game.captured_black,
        "avg_material":     avg_material,
        "avg_space":        avg_space,
        "avg_center":       avg_center,
        "saliency":         saliency_list,   # 8×8 float, or null if failed
    })


@app.route("/reset", methods=["POST"])
def reset():
    game = Game()
    game.save()
    return jsonify(get_state(game))


@app.route("/benchmark", methods=["POST"])
def benchmark():
    """
    Benchmark current position: compare hybrid engine vs Stockfish.
    Returns timing and evaluation comparison.
    """
    import time

    board = Game.load().board
    if board.is_game_over():
        return jsonify({"error": "Game is over"}), 400
    
    results = {
        "fen": board.fen(),
        "hybrid": {},
        "stockfish": {},
        "comparison": {}
    }
    
    # Benchmark hybrid engine
    hybrid_time = 0.0
    hybrid_eval = 0.0
    start = time.perf_counter()
    try:
        move, explanation, top3 = engine_move(board)
        hybrid_time = (time.perf_counter() - start) * 1000  # ms
        try:
            hybrid_eval = float(position_metrics(board).get("cnn_eval", 0))
        except Exception:
            hybrid_eval = 0.0

        results["hybrid"] = {
            "move": move.uci() if move else None,
            "san": board_to_san(board, move) if move else None,
            "time_ms": round(hybrid_time, 2),
            "eval_cp": round(hybrid_eval, 1),
            "top_3": [
                {
                    "san": board_to_san(board, m["move"]),
                    "score": round(float(m["score"]), 3)
                } for m in top3
            ]
        }
    except Exception as e:
        hybrid_time = (time.perf_counter() - start) * 1000
        results["hybrid"] = {"error": str(e), "time_ms": round(hybrid_time, 2)}
    
    # Try Stockfish benchmark (optional - will fail gracefully if not installed)
    stockfish_path = config.find_stockfish()
    if stockfish_path is None:
        results["stockfish"] = {
            "available": False,
            "note": "Stockfish not found. Set the STOCKFISH_PATH environment "
                    "variable or install stockfish on PATH.",
        }
        results["comparison"] = {"note": "Stockfish comparison unavailable"}
        return jsonify(results)

    try:
        import chess.engine
        STOCKFISH_PATH = stockfish_path
        STOCKFISH_DEPTH = config.STOCKFISH_DEPTH

        with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
            start = time.perf_counter()
            result = engine.play(board, chess.engine.Limit(depth=STOCKFISH_DEPTH))
            stockfish_time = (time.perf_counter() - start) * 1000  # ms
            
            # Get evaluation
            info = engine.analyse(board, chess.engine.Limit(depth=STOCKFISH_DEPTH))
            stockfish_eval = 0
            if info["score"].relative:
                stockfish_eval = info["score"].relative.score(mate_score=10000)
            
            results["stockfish"] = {
                "move": result.move.uci() if result.move else None,
                "san": board.san(result.move) if result.move else None,
                "time_ms": round(stockfish_time, 2),
                "eval_cp": stockfish_eval or 0,
                "depth": STOCKFISH_DEPTH
            }
            
            # Comparison metrics.
            #
            # Only unit-free comparisons are reported. The previous
            # "eval_diff_cp" field subtracted a side-to-move-relative Stockfish
            # centipawn score from the hybrid engine's score, which is NOT in
            # centipawns (it is a Ridge-weighted sum of a tanh-squashed CNN
            # output plus raw feature counts, and the Ridge intercept is not
            # applied). That subtraction mixed units and points of view, so it
            # has been removed rather than re-labelled.
            #
            # "speedup" was likewise removed: it was stockfish_time/hybrid_time,
            # which reads as a speed-up but is below 1 because this engine is
            # slower. It is replaced by an explicitly named ratio.
            if results["hybrid"].get("move") and results["stockfish"].get("move"):
                results["comparison"] = {
                    "agreement": results["hybrid"]["move"] == results["stockfish"]["move"],
                    "engine_time_ratio_vs_stockfish": (
                        round(hybrid_time / stockfish_time, 2) if stockfish_time > 0 else None
                    ),
                    "ratio_note": "engine time / Stockfish time; greater than 1 means "
                                  "this engine is SLOWER than Stockfish",
                    "eval_comparison": "not reported: the engine's score is not in "
                                       "centipawns and is not directly comparable to "
                                       "Stockfish's evaluation",
                }
    except Exception as e:
        results["stockfish"] = {"available": False,
                                "note": f"Stockfish call failed: {e}"}
        results["comparison"] = {"note": "Stockfish comparison unavailable"}
    
    return jsonify(results)


@app.route("/model_info", methods=["GET"])
def model_info():
    """
    Return Deep Learning model architecture information.
    """
    try:
        model_config = {
            "architecture": "Convolutional Neural Network",
            "input_shape": [8, 8, 12],
            **runtime.describe(cnn_model),
        }
        model_config["estimated_size_mb"] = round(model_config["total_params"] * 4 / (1024 * 1024), 2)

        # Figures below are taken from the retained outputs of
        # chess_model_FINAL.ipynb (cell 14 collection log, cell 16 correlation).
        # They describe the CNN's fit to its training target only - they are NOT
        # a measure of playing strength.
        model_config["training"] = {
            "framework": "TensorFlow/Keras",
            "target": "Stockfish centipawn evaluations (depth 8)",
            "dataset_size": "10,000 positions",
            "dataset_note": "91.5% sampled at ply 20 (after 10 full moves), the rest earlier; "
                            "no endgame or late-middlegame positions",
            "test_split": "20% holdout (~2,000 positions)",
            "correlation_vs_stockfish": 0.708,
            "correlation_note": "Pearson r between CNN output and Stockfish depth-8 "
                                "centipawn labels on the held-out split "
                                "(chess_model_FINAL.ipynb cell 16). Measures "
                                "label fit, not move quality.",
            "source": "chess_model_FINAL.ipynb retained cell outputs",
        }

        return jsonify(model_config)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)