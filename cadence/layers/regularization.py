"""Differentiable weight reparameterizations for dense and convolutional kernels."""

from dataclasses import dataclass

import numpy as np

from ..core.config import Layer
from ..core.numpy import Operation, rows
from .dense import Dense


@dataclass(frozen=True)
class WeightNorm(Operation):
    """Reparameterize output columns by their direction and a learned magnitude."""

    layer: Dense | Layer

    def __post_init__(self):
        if isinstance(self.layer, Layer):
            object.__setattr__(self, "layer", Dense(self.layer))
        if not isinstance(self.layer, Dense):
            raise TypeError("Supply a dense layer or convolution")

    @property
    def spec(self):
        return self.layer.spec

    def bind(self, *shapes):
        return type(self)(self.layer.bind(*shapes))

    def output_shape(self, *shapes):
        return self.layer.output_shape(*shapes)

    def initialize(self, rng, shape):
        params = self.layer.initialize(rng, shape)
        params["gain"] = self._norm(params["W"])
        return params

    def _norm(self, w):
        return np.sqrt(np.sum(rows(w) ** 2, axis=0) + 1e-12)

    def _weight(self, p):
        return p["gain"] * p["W"] / self._norm(p["W"])

    def _products(self, p, direction, transpose):
        w = p["W"]
        norm = self._norm(w)
        unit = w / norm
        projection = (rows(unit) * rows(direction["W"])).sum(0)
        grad = (direction["W"] - unit * projection) * p["gain"] / norm
        if transpose:
            return dict(direction, W=grad, gain=projection)
        return dict(direction, W=grad + unit * direction["gain"])

    def forward(self, inputs, params):
        return self.layer.forward(inputs, dict(params, W=self._weight(params)))

    def feedback(self, inputs, params, delta):
        return self.layer.feedback(inputs, dict(params, W=self._weight(params)), delta)

    def parameter_gradients(self, inputs, params, delta):
        grads = self.layer.parameter_gradients(
            inputs, dict(params, W=self._weight(params)), delta
        )
        return self._products(params, grads, True)

    def parameter_response(self, inputs, params, direction):
        return self.layer.parameter_response(
            inputs,
            dict(params, W=self._weight(params)),
            self._products(params, direction, False),
        )


class SpectralNorm(WeightNorm):
    """Normalize the flattened kernel using its largest singular value."""

    def initialize(self, rng, shape):
        return self.layer.initialize(rng, shape)

    def _weight(self, p):
        return p["W"] / max(np.linalg.norm(rows(p["W"]), ord=2), 1e-12)

    def _products(self, p, direction, transpose):
        w = p["W"]
        u, s, vt = np.linalg.svd(rows(w), full_matrices=False)
        g = direction["W"]
        if s[0] <= 1e-12:
            return dict(direction, W=g / 1e-12)
        ds = np.outer(u[:, 0], vt[0]).reshape(w.shape)
        left, right = (ds, w) if transpose else (w, ds)
        return dict(direction, W=g / s[0] - left * np.sum(g * right) / s[0] ** 2)
