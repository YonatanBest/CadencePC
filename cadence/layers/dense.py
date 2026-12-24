"""Trainable feature projections on the last axis."""

from dataclasses import dataclass
from math import prod

from ..core.config import Layer
from ..core.initialization import initialize
from ..core.numpy import Operation, single_input


@dataclass(frozen=True, init=False)
class Dense(Operation):
    """Apply a shared affine map to the last axis of a tensor."""

    spec: Layer

    def __init__(
        self, units: int | Layer | None = None, *, spec: Layer | None = None, **options
    ):
        if spec is not None:
            if units is not None or not isinstance(spec, Layer):
                raise TypeError("Pass either units or a Layer as spec")
            units = spec
        if units is None:
            raise TypeError("Dense requires a width or Layer")
        if isinstance(units, Layer):
            if options:
                raise ValueError("Supply layer options on the Layer specification")
            spec = units
        else:
            spec = Layer(units, **options)
        object.__setattr__(self, "spec", spec)

    def output_shape(self, *shapes):
        return (*single_input(shapes)[:-1], self.spec.units)

    def weight_shape(self, shape):
        return (shape[-1], self.spec.units)

    def initialize(self, rng, *shapes):
        shape = self.weight_shape(single_input(shapes))
        area = prod(shape[:-2])
        params = {
            "W": initialize(
                rng,
                shape,
                self.spec.initializer,
                fan_in=area * shape[-2],
                fan_out=area * shape[-1],
            )
        }
        if self.spec.bias:
            params["b"] = initialize(rng, (shape[-1],), self.spec.bias_initializer)
        return params

    def forward(self, inputs, params):
        value = inputs[0] @ params["W"]
        if "b" in params:
            value += params["b"]
        return value

    def feedback(self, inputs, params, delta):
        return (delta @ params["W"].T,)

    def parameter_gradients(self, inputs, params, delta):
        x = inputs[0].reshape(-1, inputs[0].shape[-1])
        d = delta.reshape(-1, delta.shape[-1])
        grads = {"W": x.T @ d}
        if "b" in params:
            grads["b"] = d.sum(axis=0)
        return grads

    def parameter_response(self, inputs, params, direction):
        return self.forward(inputs, direction)
