"""Nearest-neighbor expansion and the adjoint sum over repeated positions."""

from dataclasses import dataclass

import numpy as np

from ..core.numpy import Operation, single_input
from .convolution import spatial_tuple


@dataclass(frozen=True)
class Upsample2D(Operation):
    scale: int | tuple[int, ...] = 2
    dimensions = 2

    def output_shape(self, *shapes):
        shape = single_input(shapes)
        if len(shape) != self.dimensions + 1:
            raise ValueError("Wrong number of spatial axes for upsampling")
        scales = spatial_tuple(self.scale, self.dimensions, "scale")
        return (*(a * b for a, b in zip(shape[:-1], scales, strict=True)), shape[-1])

    def forward(self, inputs, params):
        x = inputs[0]
        for axis, k in enumerate(spatial_tuple(self.scale, self.dimensions, "scale"), 1):
            x = np.repeat(x, k, axis=axis)
        return x

    def feedback(self, inputs, params, delta):
        x = inputs[0]
        scales = spatial_tuple(self.scale, self.dimensions, "scale")
        axes = tuple(range(2, 2 * self.dimensions + 1, 2))
        dims = [n for pair in zip(x.shape[1:-1], scales, strict=True) for n in pair]
        return (delta.reshape(len(x), *dims, x.shape[-1]).sum(axis=axes),)


class Upsample1D(Upsample2D):
    dimensions = 1


class Upsample3D(Upsample2D):
    dimensions = 3
