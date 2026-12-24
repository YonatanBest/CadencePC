"""Graph primitives for merges, reshaping and sequence indexing."""

from dataclasses import dataclass
from math import prod

import numpy as np

from ..core.config import check_count
from ..core.numpy import Operation, Shape, single_input


def _matching(shapes: tuple[Shape, ...]) -> Shape:
    if len(shapes) < 2 or any(s != shapes[0] for s in shapes):
        raise ValueError("Expected at least two parents with identical shapes")
    return shapes[0]


class Add(Operation):
    def output_shape(self, *shapes):
        return _matching(shapes)

    def forward(self, inputs, params):
        return sum(inputs)

    def feedback(self, inputs, params, delta):
        return (delta,) * len(inputs)


class Multiply(Operation):
    def output_shape(self, *shapes):
        if len(shapes) != 2:
            raise ValueError("Multiply expects two parents")
        return _matching(shapes)

    def forward(self, inputs, params):
        return inputs[0] * inputs[1]

    def feedback(self, inputs, params, delta):
        return delta * inputs[1], delta * inputs[0]


@dataclass(frozen=True)
class Concat(Operation):
    """Concatenate along a non-batch axis. Defaults to features."""

    axis: int = -1

    def output_shape(self, *shapes):
        if len(shapes) < 2:
            raise ValueError("Concat expects two or more parents")
        axis = _axis(self.axis, len(shapes[0]))

        def without(shape):
            return shape[:axis] + shape[axis + 1 :]

        if any(without(s) != without(shapes[0]) for s in shapes):
            raise ValueError("Concat requires matching non-concatenated axes")
        output = list(shapes[0])
        output[axis] = sum(s[axis] for s in shapes)
        return tuple(output)

    def forward(self, inputs, params):
        return np.concatenate(inputs, axis=1 + _axis(self.axis, inputs[0].ndim - 1))

    def feedback(self, inputs, params, delta):
        axis = 1 + _axis(self.axis, delta.ndim - 1)
        cuts = np.cumsum([x.shape[axis] for x in inputs[:-1]])
        return tuple(np.split(delta, cuts, axis=axis))


class Flatten(Operation):
    def output_shape(self, *shapes):
        return (prod(single_input(shapes)),)

    def forward(self, inputs, params):
        return inputs[0].reshape(len(inputs[0]), -1)

    def feedback(self, inputs, params, delta):
        return (delta.reshape(inputs[0].shape),)


@dataclass(frozen=True)
class Select(Operation):
    """Select one position on the first non-batch axis, e.g. a sequence timestep."""

    index: int

    def output_shape(self, *shapes):
        shape = single_input(shapes)
        check_count("index", self.index, 0)
        if len(shape) < 2 or self.index >= shape[0]:
            raise ValueError("Select requires a valid position and a remaining feature axis")
        return shape[1:]

    def forward(self, inputs, params):
        return inputs[0][:, self.index]

    def feedback(self, inputs, params, delta):
        result = np.zeros_like(inputs[0])
        result[:, self.index] = delta
        return (result,)


def _axis(axis, ndim):
    if not isinstance(axis, int) or not -ndim <= axis < ndim:
        raise ValueError("Invalid non-batch axis")
    return axis % ndim


@dataclass(frozen=True)
class Reshape(Operation):
    shape: Shape

    def output_shape(self, *shapes):
        n = prod(single_input(shapes))
        if not self.shape or self.shape.count(-1) > 1:
            raise ValueError("Specify a shape with at most one inferred dimension")
        for dim in self.shape:
            if dim != -1:
                check_count("shape dimension", dim)
        size = abs(prod(self.shape))
        shape = tuple(n // size if d == -1 else d for d in self.shape)
        if prod(shape) != n:
            raise ValueError("Reshape must preserve the number of elements")
        return shape

    def forward(self, inputs, params):
        return inputs[0].reshape(len(inputs[0]), *self.shape)

    def feedback(self, inputs, params, delta):
        return (delta.reshape(inputs[0].shape),)


class Unflatten(Reshape):
    """Restore one example's full non-batch shape."""


@dataclass(frozen=True)
class Permute(Operation):
    axes: tuple[int, ...]

    def output_shape(self, *shapes):
        shape = single_input(shapes)
        if sorted(self.axes) != list(range(len(shape))):
            raise ValueError("Specify a permutation of all non-batch axes")
        return tuple(shape[i] for i in self.axes)

    def forward(self, inputs, params):
        return inputs[0].transpose(0, *(i + 1 for i in self.axes))

    def feedback(self, inputs, params, delta):
        return (delta.transpose(0, *(np.argsort(self.axes) + 1)),)


@dataclass(frozen=True)
class Stack(Operation):
    axis: int = 0

    def output_shape(self, *shapes):
        shape = _matching(shapes)
        axis = _axis(self.axis, len(shape) + 1)
        return (*shape[:axis], len(shapes), *shape[axis:])

    def forward(self, inputs, params):
        return np.stack(inputs, axis=1 + _axis(self.axis, inputs[0].ndim))

    def feedback(self, inputs, params, delta):
        return tuple(np.moveaxis(delta, 1 + _axis(self.axis, delta.ndim - 1), 0))


@dataclass(frozen=True)
class Mean(Operation):
    axis: int = 0
    keepdims: bool = False

    def output_shape(self, *shapes):
        shape = list(single_input(shapes))
        axis = _axis(self.axis, len(shape))
        if self.keepdims:
            shape[axis] = 1
        else:
            del shape[axis]
        if not shape:
            raise ValueError("Use keepdims=True for a scalar per example")
        return tuple(shape)

    def forward(self, inputs, params):
        x = inputs[0]
        return x.mean(axis=1 + _axis(self.axis, x.ndim - 1), keepdims=self.keepdims)

    def feedback(self, inputs, params, delta):
        x = inputs[0]
        axis = 1 + _axis(self.axis, x.ndim - 1)
        d = delta if self.keepdims else np.expand_dims(delta, axis)
        return (np.broadcast_to(d, x.shape) / x.shape[axis],)
