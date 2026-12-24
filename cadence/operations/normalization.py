"""Channel-last normalization and its local derivatives."""

from dataclasses import dataclass, field, replace
from math import isfinite

import numpy as np

from ..core.config import check_count
from ..core.numpy import Operation, rows, single_input


def _normalize(x, axes, epsilon, *, center=True):
    values = x - x.mean(axis=axes, keepdims=True) if center else x
    inv = 1 / np.sqrt((values**2).mean(axis=axes, keepdims=True) + epsilon)
    return values * inv, inv


def _feedback(g, y, inv, axes, *, center=True):
    projected = g - y * (g * y).mean(axis=axes, keepdims=True)
    if center:
        projected = projected - g.mean(axis=axes, keepdims=True)
    return projected * inv


@dataclass(frozen=True)
class LayerNorm(Operation):
    epsilon: float = 1e-5

    def output_shape(self, *shapes):
        if not isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        return single_input(shapes)

    def initialize(self, rng, shape):
        return {"scale": np.ones(shape[-1]), "offset": np.zeros(shape[-1])}

    def _normalized(self, x):
        return _normalize(x, -1, self.epsilon)

    def forward(self, inputs, params):
        normalized, _ = self._normalized(inputs[0])
        return normalized * params["scale"] + params.get("offset", 0.0)

    def feedback(self, inputs, params, delta):
        y, inv = self._normalized(inputs[0])
        return (_feedback(delta * params["scale"], y, inv, -1),)

    def parameter_gradients(self, inputs, params, delta):
        normalized, _ = self._normalized(inputs[0])
        grads = {"scale": rows(delta * normalized).sum(0)}
        if "offset" in params:
            grads["offset"] = rows(delta).sum(0)
        return grads

    def parameter_response(self, inputs, params, direction):
        return self.forward(inputs, direction)


class RMSNorm(LayerNorm):
    def initialize(self, rng, shape):
        return {"scale": np.ones(shape[-1])}

    def _normalized(self, x):
        return _normalize(x, -1, self.epsilon, center=False)

    def feedback(self, inputs, params, delta):
        y, inv = self._normalized(inputs[0])
        return (_feedback(delta * params["scale"], y, inv, -1, center=False),)


@dataclass(frozen=True, init=False)
class GroupNorm(LayerNorm):
    groups: int

    def __init__(self, groups, epsilon=1e-5):
        super().__init__(epsilon)
        check_count("groups", groups)
        object.__setattr__(self, "groups", groups)

    def output_shape(self, *shapes):
        shape = super().output_shape(*shapes)
        if shape[-1] % self.groups:
            raise ValueError("GroupNorm requires a multiple of groups channels")
        return shape

    def _group(self, x):
        grouped = x.reshape(*x.shape[:-1], self.groups, -1)
        axes = (*range(1, x.ndim - 1), -1)
        return grouped, axes

    def _normalized(self, x):
        grouped, axes = self._group(x)
        y, inv = _normalize(grouped, axes, self.epsilon)
        return y.reshape(x.shape), inv

    def feedback(self, inputs, params, delta):
        x = inputs[0]
        grouped, axes = self._group(x)
        y, inv = _normalize(grouped, axes, self.epsilon)
        g = (delta * params["scale"]).reshape(grouped.shape)
        return (_feedback(g, y, inv, axes).reshape(x.shape),)


class InstanceNorm(LayerNorm):
    """Normalize spatial positions independently for each channel and example."""

    def output_shape(self, *shapes):
        shape = super().output_shape(*shapes)
        if len(shape) < 2:
            raise ValueError("InstanceNorm requires at least one spatial dimension")
        return shape

    def _normalized(self, x):
        return _normalize(x, tuple(range(1, x.ndim - 1)), self.epsilon)

    def feedback(self, inputs, params, delta):
        y, inv = self._normalized(inputs[0])
        return (_feedback(delta * params["scale"], y, inv, tuple(range(1, y.ndim - 1))),)


@dataclass(frozen=True)
class BatchNorm(LayerNorm):
    """Training uses current statistics. Inference reads the committed moving averages."""

    momentum: float = 0.1
    running_mean: np.ndarray | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    running_var: np.ndarray | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    _training: bool = field(default=False, repr=False, kw_only=True)
    ranks = (1, 2, 3, 4)

    @property
    def couples_examples(self):
        return self._training

    def output_shape(self, *shapes):
        shape = super().output_shape(*shapes)
        if len(shape) not in self.ranks:
            raise ValueError("Incompatible batch normalization dimensions")
        if not 0 <= self.momentum <= 1:
            raise ValueError("Momentum must be in [0, 1]")
        return shape

    def for_batch(self, shape, size, rng):
        return replace(self, _training=True)

    def after_batch(self, inputs):
        x = rows(inputs[0])
        m = self.momentum
        mean = (1 - m) * (0.0 if self.running_mean is None else self.running_mean) + m * x.mean(
            0
        )
        var = (1 - m) * (1.0 if self.running_var is None else self.running_var) + m * x.var(0)
        return replace(self, running_mean=mean, running_var=var, _training=False)

    def _normalized(self, x):
        if self._training:
            return _normalize(x, tuple(range(x.ndim - 1)), self.epsilon)
        mean = 0.0 if self.running_mean is None else self.running_mean
        var = 1.0 if self.running_var is None else self.running_var
        inv = 1 / np.sqrt(var + self.epsilon)
        return (x - mean) * inv, inv

    def feedback(self, inputs, params, delta):
        y, inv = self._normalized(inputs[0])
        g = delta * params["scale"]
        if not self._training:
            return (g * inv,)
        return (_feedback(g, y, inv, tuple(range(g.ndim - 1))),)


class BatchNorm1D(BatchNorm):
    ranks = (1, 2)


class BatchNorm2D(BatchNorm):
    ranks = (3,)


class BatchNorm3D(BatchNorm):
    ranks = (4,)
