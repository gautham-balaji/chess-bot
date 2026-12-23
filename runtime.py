"""Loads the network and the Ridge weights, with or without TensorFlow.

TensorFlow is the reference: the model was trained with it and the regression
tests lock its numbers, so it is used whenever it is installed. It also needs
about 750 MB of memory and 1.4 GB of disk, which rules out small hosts.

Without it, the same weights run through ONNX Runtime from models/cnn_model.onnx.
scripts/export_onnx.py writes those files and tests/unit/test_runtime.py checks
that both give the same moves. Set CHESS_BOT_RUNTIME to "onnx" or "tensorflow"
to choose by hand.
"""
from __future__ import annotations

import json
import os
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from config import CNN_MODEL_PATH, MODELS_DIR, WEIGHT_MODEL_PATH

ONNX_MODEL_PATH = MODELS_DIR / "cnn_model.onnx"
ONNX_SALIENCY_PATH = MODELS_DIR / "saliency.onnx"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"

RUNTIME = os.environ.get("CHESS_BOT_RUNTIME") or (
    "tensorflow" if find_spec("tensorflow") else "onnx"
)


class OnnxModel:
    """The parts of the Keras model that the engine and the app use."""

    def __init__(self):
        self.card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        self.input_shape = tuple(self.card["input_shape"])
        self._scores = self._open(ONNX_MODEL_PATH)
        self._saliency = None

    @staticmethod
    def _open(path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        # Batches change size with every position, so a memory arena only grows.
        options.enable_cpu_mem_arena = False
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def predict(self, planes, verbose=0):
        return self._scores.run(None, {"board": np.asarray(planes, np.float32)})[0]

    def saliency(self, planes):
        if self._saliency is None:
            self._saliency = self._open(ONNX_SALIENCY_PATH)
        return self._saliency.run(None, {"board": np.asarray(planes, np.float32)})[0]

    def describe(self):
        return {k: self.card[k] for k in ("layers", "total_params", "trainable_params")}


def _load():
    if RUNTIME == "tensorflow":
        import pickle

        from tensorflow.keras.models import load_model

        with open(WEIGHT_MODEL_PATH, "rb") as f:
            return load_model(str(CNN_MODEL_PATH), compile=False), pickle.load(f)

    model = OnnxModel()
    ridge = model.card["ridge"]
    return model, SimpleNamespace(coef_=np.array(ridge["coef"]), intercept_=ridge["intercept"])


cnn_model, weight_model = _load()


def saliency(model, planes, steps=50):
    """Integrated Gradients from an empty board: how much each square moved the score."""
    if isinstance(model, OnnxModel):
        return model.saliency(planes)

    import tensorflow as tf

    board = tf.constant(planes[np.newaxis], dtype=tf.float32)
    along = tf.linspace(0.0, 1.0, steps + 1)[:, None, None, None] * board
    with tf.GradientTape() as tape:
        tape.watch(along)
        scores = model(along, training=False)
    grads = tf.reduce_mean(tape.gradient(scores, along), axis=0)
    return tf.reduce_sum(tf.abs(board[0] * grads), axis=-1).numpy()


def describe(model):
    """Layers and sizes for the model dialog."""
    if isinstance(model, OnnxModel):
        return model.describe()

    model.predict(np.zeros((1, 8, 8, 12), dtype=np.float32), verbose=0)
    layers = [
        {
            "index": i,
            "name": layer.name,
            "type": layer.__class__.__name__,
            "output_shape": str(layer.output.shape),
            "params": int(layer.count_params()),
        }
        for i, layer in enumerate(model.layers)
    ]
    return {
        "layers": layers,
        "total_params": sum(layer["params"] for layer in layers),
        "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
    }
