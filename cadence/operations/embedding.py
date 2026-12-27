"""Learned vectors for discrete, fixed input tokens."""

from dataclasses import dataclass

import numpy as np

from ..core.config import check_count
from ..core.numpy import Operation, single_input


def add_positions(x, positions):
    """Add the prefix of a learned position table to a sequence of embeddings."""
    length = x.shape[-2]
    if length > positions.shape[0] or x.shape[-1] != positions.shape[-1]:
        raise ValueError("The position table must cover the sequence length and feature width")
    return x + positions[:length]


@dataclass(frozen=True)
class Embedding(Operation):
    """Token IDs are discrete. Only the lookup table is differentiable."""

    vocab_size: int
    dim: int
    requires_input = True

    def output_shape(self, *shapes):
        check_count("vocab_size", self.vocab_size)
        check_count("dim", self.dim)
        return (*single_input(shapes), self.dim)

    def initialize(self, rng, shape):
        return {"table": rng.normal(0, self.dim**-0.5, (self.vocab_size, self.dim))}

    def _indices(self, x):
        if np.any((x < 0) | (x >= self.vocab_size) | (x != np.floor(x))):
            raise ValueError("Embedding expects integer token IDs in [0, vocab_size)")
        return x.astype(np.intp)

    def forward(self, inputs, params):
        return params["table"][self._indices(inputs[0])]

    def feedback(self, inputs, params, delta):
        return (np.zeros_like(inputs[0]),)

    def parameter_gradients(self, inputs, params, delta):
        table = np.zeros_like(params["table"])
        np.add.at(table, self._indices(inputs[0]), delta)
        return {"table": table}

    def parameter_response(self, inputs, params, direction):
        return self.forward(inputs, direction)


@dataclass(frozen=True)
class PositionalEncoding(Operation):
    """Add sinusoidal or learned position vectors to (time, features) sequences."""

    learned: bool = False

    def output_shape(self, *shapes):
        shape = single_input(shapes)
        if len(shape) != 2:
            raise ValueError("PositionalEncoding requires (time, features)")
        if not isinstance(self.learned, bool):
            raise TypeError("learned must be a boolean")
        return shape

    def initialize(self, rng, shape):
        return {"positions": rng.normal(0, 0.02, shape)} if self.learned else {}

    def forward(self, inputs, params):
        x = inputs[0]
        if self.learned:
            return add_positions(x, params["positions"])
        length, width = x.shape[1:]
        angles = np.arange(length)[:, None] / (10000 ** (np.arange(0, width, 2) / width))
        positions = np.empty((length, width))
        positions[:, 0::2] = np.sin(angles)
        positions[:, 1::2] = np.cos(angles[:, : width // 2])
        return x + positions

    def feedback(self, inputs, params, delta):
        return (delta,)

    def parameter_gradients(self, inputs, params, delta):
        return {"positions": delta.sum(axis=0)} if self.learned else {}

    def parameter_response(self, inputs, params, direction):
        if not self.learned:
            return np.zeros_like(inputs[0])
        return np.broadcast_to(direction["positions"], inputs[0].shape)
