"""Write the files that let the app run without TensorFlow.

    pip install -r requirements-dev.txt tf2onnx onnx
    python -m scripts.export_onnx

Reads models/cnn_model.keras and models/weight_model.pkl. Writes:
    models/cnn_model.onnx    the network
    models/saliency.onnx     Integrated Gradients on the same network, 50 steps
    models/model_card.json   layers, sizes and the Ridge weights
"""
import json
import os

os.environ["CHESS_BOT_RUNTIME"] = "tensorflow"

import onnx
import tensorflow as tf
import tf2onnx

import runtime

STEPS = 50
model = runtime.cnn_model


@tf.function(input_signature=[tf.TensorSpec((None, 8, 8, 12), tf.float32, "board")])
def score(board):
    return model(board, training=False)


def input_gradient(x):
    """d(score)/d(input), written out so that ONNX has every operation it needs."""
    undo = []
    batch = x.shape[0]
    for layer in model.layers:
        kind = type(layer).__name__
        if kind == "Conv2D":
            shape, kernel = x.shape, layer.kernel
            x = tf.nn.relu(tf.nn.bias_add(tf.nn.conv2d(x, kernel, 1, "SAME"), layer.bias))
            on = tf.cast(x > 0, tf.float32)
            undo.append(
                lambda g, on=on, k=kernel, s=shape: tf.nn.conv2d_transpose(g * on, k, s, 1, "SAME")
            )
        elif kind == "BatchNormalization":
            scale = layer.gamma / tf.sqrt(layer.moving_variance + layer.epsilon)
            x = (x - layer.moving_mean) * scale + layer.beta
            undo.append(lambda g, s=scale: g * s)
        elif kind == "Flatten":
            shape = x.shape
            x = tf.reshape(x, (batch, -1))
            undo.append(lambda g, s=shape: tf.reshape(g, s))
        elif kind == "Dense":
            x = tf.matmul(x, layer.kernel) + layer.bias
            on = tf.ones_like(x)
            if layer.activation.__name__ == "relu":
                x = tf.nn.relu(x)
                on = tf.cast(x > 0, tf.float32)
            # Written this way round so both directions can share one copy of the kernel.
            undo.append(
                lambda g, on=on, k=layer.kernel: tf.transpose(tf.matmul(k, g * on, transpose_b=True))
            )
    grad = tf.ones((batch, 1))
    for step in reversed(undo):
        grad = step(grad)
    return grad


@tf.function(input_signature=[tf.TensorSpec((8, 8, 12), tf.float32, "board")])
def saliency(board):
    along = tf.reshape(tf.linspace(0.0, 1.0, STEPS + 1), (STEPS + 1, 1, 1, 1)) * board
    grads = tf.reduce_mean(input_gradient(tf.ensure_shape(along, (STEPS + 1, 8, 8, 12))), axis=0)
    return tf.reduce_sum(tf.abs(board * grads), axis=-1)


def share_weights(path):
    """The gradient reads every weight twice. Keep one copy of each."""
    graph = onnx.load(str(path))
    seen, swap = {}, {}
    for weight in list(graph.graph.initializer):
        first = seen.setdefault((weight.raw_data, tuple(weight.dims), weight.data_type), weight.name)
        if first != weight.name:
            swap[weight.name] = first
            graph.graph.initializer.remove(weight)
    for node in graph.graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = swap.get(name, name)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))


for function, path in ((score, runtime.ONNX_MODEL_PATH), (saliency, runtime.ONNX_SALIENCY_PATH)):
    tf2onnx.convert.from_function(
        function, input_signature=function.input_signature, output_path=str(path), opset=17
    )
    share_weights(path)

ridge = runtime.weight_model
card = {
    "input_shape": list(model.input_shape),
    **runtime.describe(model),
    "ridge": {"coef": [float(c) for c in ridge.coef_], "intercept": float(ridge.intercept_)},
}
runtime.MODEL_CARD_PATH.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
print("Wrote", runtime.ONNX_MODEL_PATH.name, runtime.ONNX_SALIENCY_PATH.name, runtime.MODEL_CARD_PATH.name)
