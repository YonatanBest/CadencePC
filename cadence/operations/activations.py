"""Feature activations and matrix-free Jacobian products."""

from dataclasses import dataclass
from math import erf, pi, sqrt

import numpy as np

from ..core.config import ACTIVATIONS
from ..core.numpy import Operation, rows, single_input


def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


def log_softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _cdf(x):
    return 0.5 * (1 + np.vectorize(erf, otypes=[float])(x / sqrt(2)))


def activate(activation, x):
    match activation:
        case "linear":
            return x
        case "tanh":
            return np.tanh(x)
        case "sigmoid":
            return sigmoid(x)
        case "relu":
            return np.maximum(x, 0)
        case "relu6":
            return np.clip(x, 0, 6)
        case "leaky_relu":
            return np.where(x > 0, x, 0.01 * x)
        case "elu" | "selu":
            scale, alpha = (
                (1.0, 1.0) if activation == "elu" else (1.0507009873554805, 1.6732632423543772)
            )
            return scale * (np.maximum(x, 0) + alpha * np.expm1(np.minimum(x, 0)))
        case "softplus":
            return np.logaddexp(0, x)
        case "softsign":
            return x / (1 + np.abs(x))
        case "silu" | "swish":
            return x * sigmoid(x)
        case "mish":
            return x * np.tanh(np.logaddexp(0, x))
        case "gelu":
            return x * _cdf(x)
        case "hard_sigmoid":
            return np.clip(x / 6 + 0.5, 0, 1)
        case "hard_swish":
            return x * np.clip(x / 6 + 0.5, 0, 1)
        case "softmax":
            return np.exp(log_softmax(x))
        case "log_softmax":
            return log_softmax(x)
        case _:
            raise ValueError(f"Unknown activation {activation!r}")


def slope(activation, h, x=None):
    """Pointwise derivative. Non-injective activations need the preactivation x."""
    match activation:
        case "linear":
            return 1.0
        case "tanh":
            return 1 - h * h
        case "sigmoid":
            return h * (1 - h)
        case "relu":
            return h > 0
        case "relu6":
            return (h > 0) & (h < 6)
        case "leaky_relu":
            return np.where(h > 0, 1.0, 0.01)
        case "elu":
            return np.where(h > 0, 1.0, h + 1)
        case "selu":
            return np.where(h > 0, 1.0507009873554805, h + 1.7580993408473766)
        case "softplus":
            return -np.expm1(-h)
        case "softsign":
            return (1 - np.abs(h)) ** 2
        case "hard_sigmoid":
            return ((h > 0) & (h < 1)) / 6
    if x is None:
        raise ValueError("Use activation_product with the raw prediction")
    match activation:
        case "silu" | "swish":
            s = sigmoid(x)
            return s + x * s * (1 - s)
        case "mish":
            t = np.tanh(np.logaddexp(0, x))
            return t + x * (1 - t * t) * sigmoid(x)
        case "gelu":
            return _cdf(x) + x * np.exp(-0.5 * x * x) / sqrt(2 * pi)
        case "hard_swish":
            return np.where(x <= -3, 0, np.where(x >= 3, 1, x / 3 + 0.5))
    raise ValueError("Use activation_product for coupled activations")


def activation_product(name, x, h, vector, *, transpose=True):
    """Apply J.T for feedback and J for adaptive parameter responses."""
    if name == "softmax":
        return h * (vector - (vector * h).sum(axis=-1, keepdims=True))
    if name == "log_softmax":
        p = np.exp(h)
        if transpose:
            return vector - p * vector.sum(axis=-1, keepdims=True)
        return vector - (vector * p).sum(axis=-1, keepdims=True)
    return vector * slope(name, h, x)


@dataclass(frozen=True)
class Activation(Operation):
    name: str

    def output_shape(self, *shapes):
        if self.name not in ACTIVATIONS or self.name == "auto":
            raise ValueError("Choose an explicit activation")
        return single_input(shapes)

    def forward(self, inputs, params):
        return activate(self.name, inputs[0])

    def feedback(self, inputs, params, delta):
        return (activation_product(self.name, inputs[0], self.forward(inputs, params), delta),)


@dataclass(frozen=True)
class PReLU(Operation):
    initial: float = 0.25

    def output_shape(self, *shapes):
        return single_input(shapes)

    def initialize(self, rng, shape):
        return {"alpha": np.full(shape[-1], self.initial)}

    def forward(self, inputs, params):
        x = inputs[0]
        return np.where(x >= 0, x, params["alpha"] * x)

    def feedback(self, inputs, params, delta):
        return (delta * np.where(inputs[0] >= 0, 1.0, params["alpha"]),)

    def parameter_gradients(self, inputs, params, delta):
        return {"alpha": rows(np.minimum(inputs[0], 0) * delta).sum(0)}

    def parameter_response(self, inputs, params, direction):
        return np.minimum(inputs[0], 0) * direction["alpha"]


class GLU(Operation):
    """Split the feature axis into values and gates."""

    gate = "sigmoid"

    def output_shape(self, *shapes):
        shape = single_input(shapes)
        if shape[-1] % 2:
            raise ValueError("Gated units require an even feature width")
        return (*shape[:-1], shape[-1] // 2)

    def forward(self, inputs, params):
        a, b = np.split(inputs[0], 2, axis=-1)
        return a * activate(self.gate, b)

    def feedback(self, inputs, params, delta):
        a, b = np.split(inputs[0], 2, axis=-1)
        h = activate(self.gate, b)
        return (np.concatenate((delta * h, delta * a * slope(self.gate, h, b)), axis=-1),)


class SwiGLU(GLU):
    gate = "silu"
