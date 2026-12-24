"""Channel-last convolution, transposed convolution and their local derivatives."""

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from ..core.config import Layer, check_count
from ..core.numpy import rows, single_input
from .dense import Dense


def spatial_tuple(value, dimensions, label, minimum=1):
    parts = (value,) * dimensions if isinstance(value, Integral) else value
    if not isinstance(parts, (list, tuple)) or len(parts) != dimensions:
        raise ValueError(f"{label} must give {dimensions} spatial dimensions")
    for part in parts:
        check_count(label, part, minimum)
    return tuple(map(int, parts))


def geometry(spatial, kernel, stride, dilation, padding, transpose=False):
    """Output sizes and leading padding. Same padding puts any odd extra cell last."""
    if isinstance(padding, str):
        if padding not in ("same", "valid"):
            raise ValueError("padding must be valid, same, or nonnegative")
        pads = (0,) * len(spatial)
    else:
        pads = spatial_tuple(padding, len(spatial), "padding", 0)
    sizes, starts = [], []
    for n, k, s, d, p in zip(spatial, kernel, stride, dilation, pads, strict=True):
        effective = (k - 1) * d + 1
        if padding == "same":
            size = n * s if transpose else (n + s - 1) // s
            pad = effective - s if transpose else (size - 1) * s + effective - n
            p = max(0, pad) // 2
        else:
            size = (
                (n - 1) * s + effective - 2 * p
                if transpose
                else (n + 2 * p - effective) // s + 1
            )
        if size < 1:
            raise ValueError("Spatial operation has an empty output")
        sizes.append(size)
        starts.append(p)
    return tuple(sizes), tuple(starts)


@dataclass(frozen=True, init=False)
class Convolution(Dense):
    dimensions = 2
    transpose = False
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    dilation: tuple[int, ...]
    padding: str | tuple[int, ...]
    groups: int

    def __init__(
        self,
        filters,
        kernel_size=3,
        *,
        stride=1,
        padding="valid",
        dilation=1,
        groups=1,
        **options,
    ):
        if isinstance(filters, Layer):
            if options:
                raise ValueError("Supply layer options on the Layer specification")
            spec = filters
        else:
            spec = Layer(filters, **options)
        super().__init__(spec)
        check_count("groups", groups)
        object.__setattr__(self, "groups", groups)
        for label, value in (
            ("kernel_size", kernel_size),
            ("stride", stride),
            ("dilation", dilation),
        ):
            object.__setattr__(self, label, spatial_tuple(value, self.dimensions, label))
        if not isinstance(padding, str):
            padding = spatial_tuple(padding, self.dimensions, "padding", 0)
        object.__setattr__(self, "padding", padding)

    def _geometry(self, shape):
        if len(shape) != self.dimensions + 1:
            raise ValueError(f"Expected {self.dimensions} spatial axes followed by channels")
        if shape[-1] % self.groups or self.spec.units % self.groups:
            raise ValueError("Input and output channels must be divisible by groups")
        return geometry(
            shape[:-1],
            self.kernel_size,
            self.stride,
            self.dilation,
            self.padding,
            self.transpose,
        )

    def output_shape(self, *shapes):
        spatial, _ = self._geometry(single_input(shapes))
        return (*spatial, self.spec.units)

    def weight_shape(self, shape):
        return (*self.kernel_size, shape[-1] // self.groups, self.spec.units)

    def _edges(self, shape):
        """Yield aligned slices, omitting padded zeros and swapping sides for transpose."""
        out, pads = self._geometry(shape)
        source, dest = (out, shape[:-1]) if self.transpose else (shape[:-1], out)
        ci, co = shape[-1] // self.groups, self.spec.units // self.groups
        for kernel_index in np.ndindex(*self.kernel_size):
            src, dst = [], []
            for n, m, index, step, d, p in zip(
                source, dest, kernel_index, self.stride, self.dilation, pads, strict=True
            ):
                offset = index * d - p
                start = max(0, (-offset + step - 1) // step)
                stop = min(m, (n - offset + step - 1) // step)
                if stop <= start:
                    break
                src.append(slice(start * step + offset, stop * step + offset, step))
                dst.append(slice(start, stop))
            else:
                if self.transpose:
                    src, dst = dst, src
                for g in range(self.groups):
                    a = slice(g * ci, (g + 1) * ci)
                    b = slice(g * co, (g + 1) * co)
                    yield (
                        (slice(None), *src, a),
                        (slice(None), *dst, b),
                        (*kernel_index, slice(None), b),
                    )

    def forward(self, inputs, params):
        x = inputs[0]
        y = np.zeros((len(x), *self.output_shape(x.shape[1:])))
        for src, dst, k in self._edges(x.shape[1:]):
            y[dst] += x[src] @ params["W"][k]
        if "b" in params:
            y += params["b"]
        return y

    def feedback(self, inputs, params, delta):
        result = np.zeros_like(inputs[0])
        for src, dst, k in self._edges(result.shape[1:]):
            result[src] += delta[dst] @ params["W"][k].T
        return (result,)

    def parameter_gradients(self, inputs, params, delta):
        x = inputs[0]
        dw = np.zeros_like(params["W"])
        for src, dst, k in self._edges(x.shape[1:]):
            dw[k] = rows(x[src]).T @ rows(delta[dst])
        grads = {"W": dw}
        if "b" in params:
            grads["b"] = rows(delta).sum(0)
        return grads


class Conv1D(Convolution):
    dimensions = 1


class Conv2D(Convolution):
    dimensions = 2


class Conv3D(Convolution):
    dimensions = 3


class ConvTranspose1D(Conv1D):
    transpose = True


class ConvTranspose2D(Conv2D):
    transpose = True


class ConvTranspose3D(Conv3D):
    transpose = True


@dataclass(frozen=True, init=False)
class DepthwiseConv2D(Conv2D):
    """Resolve the number of groups from the input channels during compilation."""

    depth_multiplier: int

    def __init__(self, kernel_size=3, *, depth_multiplier=1, **options):
        check_count("depth_multiplier", depth_multiplier)
        if "groups" in options:
            raise ValueError("DepthwiseConv2D determines its own groups")
        # The final width is unknown until bind. Validate rank against that
        # width there, allowing e.g. rank=2 with three input channels.
        rank = options.get("rank")
        width = max(rank, depth_multiplier) if isinstance(rank, Integral) else depth_multiplier
        super().__init__(width, kernel_size, **options)
        object.__setattr__(self, "depth_multiplier", depth_multiplier)

    def bind(self, *shapes):
        channels = single_input(shapes)[-1]
        spec = replace(self.spec, units=channels * self.depth_multiplier)
        return Conv2D(
            spec,
            self.kernel_size,
            groups=channels,
            stride=self.stride,
            dilation=self.dilation,
            padding=self.padding,
        )

    def output_shape(self, *shapes):
        return self.bind(*shapes).output_shape(*shapes)

    def weight_shape(self, shape):
        return self.bind(shape).weight_shape(shape)

    def _edges(self, shape):
        return self.bind(shape)._edges(shape)


@dataclass(frozen=True, init=False)
class SeparableConv2D(Conv2D):
    """Depthwise convolution followed by a learned channel projection, then activation."""

    depth_multiplier: int

    def __init__(self, filters, kernel_size=3, *, depth_multiplier=1, **options):
        super().__init__(filters, kernel_size, **options)
        check_count("depth_multiplier", depth_multiplier)
        if self.groups != 1:
            raise ValueError("SeparableConv2D determines its own groups")
        object.__setattr__(self, "depth_multiplier", depth_multiplier)

    def _depthwise(self, channels):
        return Conv2D(
            channels * self.depth_multiplier,
            self.kernel_size,
            stride=self.stride,
            dilation=self.dilation,
            padding=self.padding,
            groups=channels,
            bias=False,
            initializer=self.spec.initializer,
            use_v=False,
        )

    def initialize(self, rng, shape):
        conv = self._depthwise(shape[-1])
        params = Dense(self.spec).initialize(rng, conv.output_shape(shape))
        params["kernel"] = conv.initialize(rng, shape)["W"]
        return params

    def _hidden(self, inputs, params):
        return self._depthwise(inputs[0].shape[-1]).forward(inputs, {"W": params["kernel"]})

    def forward(self, inputs, params):
        return Dense(self.spec).forward((self._hidden(inputs, params),), params)

    def feedback(self, inputs, params, delta):
        conv = self._depthwise(inputs[0].shape[-1])
        return conv.feedback(inputs, {"W": params["kernel"]}, delta @ params["W"].T)

    def parameter_gradients(self, inputs, params, delta):
        conv = self._depthwise(inputs[0].shape[-1])
        hidden = self._hidden(inputs, params)
        grads = Dense(self.spec).parameter_gradients((hidden,), params, delta)
        grads["kernel"] = conv.parameter_gradients(
            inputs, {"W": params["kernel"]}, delta @ params["W"].T
        )["W"]
        return grads

    def parameter_response(self, inputs, params, direction):
        hidden = self._hidden(inputs, params)
        return (
            Dense(self.spec).forward((hidden,), direction)
            + self._hidden(inputs, direction) @ params["W"]
        )
