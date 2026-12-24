"""Channel-last pooling. Padded cells never receive feedback or dilute averages."""

from dataclasses import dataclass
from math import prod

import numpy as np

from ..core.numpy import Operation, single_input
from .convolution import geometry, spatial_tuple


class _Pool(Operation):
    dimensions = 2
    average = False
    squeeze = False

    def output_shape(self, *shapes):
        shape = single_input(shapes)
        if len(shape) != self.dimensions + 1:
            raise ValueError(f"Pooling expects {self.dimensions} spatial axes and channels")
        spatial, _ = self._windows(shape[:-1])
        return (shape[-1],) if self.squeeze else (*spatial, shape[-1])

    def _apply(self, x, delta=None):
        spatial, windows = self._windows(x.shape[1:-1])
        shape = (len(x), *spatial, x.shape[-1])
        if delta is None:
            result = np.empty(shape)
        else:
            delta = delta.reshape(shape)
            result = np.zeros_like(x)
        for idx in np.ndindex(spatial):
            region = (slice(None), *(windows[i][p] for i, p in enumerate(idx)), slice(None))
            chunk = x[region]
            if self.average:
                count = prod(chunk.shape[1:-1])
                if delta is None:
                    result[(slice(None), *idx)] = chunk.mean(axis=tuple(range(1, x.ndim - 1)))
                else:
                    d = delta[(slice(None), *idx)]
                    result[region] += (
                        d.reshape(len(x), *(1,) * self.dimensions, x.shape[-1]) / count
                    )
            else:
                flat = chunk.reshape(len(x), -1, x.shape[-1])
                if delta is None:
                    result[(slice(None), *idx)] = flat.max(1)
                else:
                    routed = np.zeros_like(flat)
                    winners = flat.argmax(axis=1, keepdims=True)
                    np.put_along_axis(
                        routed, winners, delta[(slice(None), *idx)][:, None, :], axis=1
                    )
                    result[region] += routed.reshape(chunk.shape)
        if self.squeeze and delta is None:
            return result.reshape(len(x), -1)
        return result

    def forward(self, inputs, params):
        return self._apply(inputs[0])

    def feedback(self, inputs, params, delta):
        return (self._apply(inputs[0], delta),)


@dataclass(frozen=True)
class MaxPool2D(_Pool):
    size: int | tuple[int, ...] = 2
    stride: int | tuple[int, ...] | None = None
    padding: str | int | tuple[int, ...] = "valid"

    def _windows(self, shape):
        n = self.dimensions
        size = spatial_tuple(self.size, n, "size")
        stride = size if self.stride is None else spatial_tuple(self.stride, n, "stride")
        out, pads = geometry(shape, size, stride, (1,) * n, self.padding)
        windows = []
        for length, k, s, m, p in zip(shape, size, stride, out, pads, strict=True):
            slices = [slice(max(0, i * s - p), min(length, i * s - p + k)) for i in range(m)]
            if any(w.stop <= w.start for w in slices):
                raise ValueError("Padding created an empty pooling window")
            windows.append(slices)
        return out, windows


class MaxPool1D(MaxPool2D):
    dimensions = 1


class MaxPool3D(MaxPool2D):
    dimensions = 3


class AvgPool1D(MaxPool1D):
    average = True


class AvgPool2D(MaxPool2D):
    average = True


class AvgPool3D(MaxPool3D):
    average = True


@dataclass(frozen=True)
class AdaptiveMaxPool2D(_Pool):
    output_size: int | tuple[int, ...]

    def _windows(self, shape):
        out = spatial_tuple(self.output_size, self.dimensions, "output_size")
        windows = []
        for n, m in zip(shape, out, strict=True):
            windows.append([slice(i * n // m, ((i + 1) * n + m - 1) // m) for i in range(m)])
        return out, windows


class AdaptiveMaxPool1D(AdaptiveMaxPool2D):
    dimensions = 1


class AdaptiveMaxPool3D(AdaptiveMaxPool2D):
    dimensions = 3


class AdaptiveAvgPool1D(AdaptiveMaxPool1D):
    average = True


class AdaptiveAvgPool2D(AdaptiveMaxPool2D):
    average = True


class AdaptiveAvgPool3D(AdaptiveMaxPool3D):
    average = True


class GlobalMaxPool2D(AdaptiveMaxPool2D):
    squeeze = True

    def __init__(self):
        super().__init__(1)


class GlobalMaxPool1D(GlobalMaxPool2D):
    dimensions = 1


class GlobalMaxPool3D(GlobalMaxPool2D):
    dimensions = 3


class GlobalAvgPool1D(GlobalMaxPool1D):
    average = True


class GlobalAvgPool2D(GlobalMaxPool2D):
    average = True


class GlobalAvgPool3D(GlobalMaxPool3D):
    average = True
