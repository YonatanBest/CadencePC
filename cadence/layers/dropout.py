"""Inverted dropout with one mask per example per supervised solve."""

from dataclasses import dataclass, field, replace

import numpy as np

from ..core.numpy import Operation, single_input


def inverted_mask(rng, shape, rate):
    return (rng.random(shape) >= rate) / (1 - rate)


@dataclass(frozen=True)
class Dropout(Operation):
    rate: float = 0.5
    _mask: np.ndarray | None = field(default=None, repr=False, compare=False, kw_only=True)

    def output_shape(self, *shapes):
        if not 0 <= self.rate < 1:
            raise ValueError("Dropout rate must be in [0, 1)")
        return single_input(shapes)

    def mask_shape(self, shape):
        return shape

    def for_batch(self, shape, size, rng):
        if not self.rate:
            return self
        mask = inverted_mask(rng, (size, *self.mask_shape(shape)), self.rate)
        return replace(self, _mask=mask)

    def subset(self, keep):
        return self if self._mask is None else replace(self, _mask=self._mask[keep])

    def forward(self, inputs, params):
        return inputs[0] if self._mask is None else inputs[0] * self._mask

    def feedback(self, inputs, params, delta):
        return (self.forward((delta,), params),)


class SpatialDropout(Dropout):
    """Drop whole channels. Every spatial position shares the same channel mask."""

    def mask_shape(self, shape):
        return (1,) * (len(shape) - 1) + (shape[-1],)


class DropPath(Dropout):
    """Keep or drop an entire residual branch per example."""

    def mask_shape(self, shape):
        return (1,) * len(shape)
