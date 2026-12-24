"""Leaky integrate-and-fire dynamics with a smooth surrogate for spike feedback."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..core.numpy import Operation, single_input


@dataclass(frozen=True)
class LIF(Operation):
    """Map time-indexed currents to spikes using a subtractive reset and zero initial voltage."""

    threshold: float = 1.0
    decay: float = 0.9
    slope: float = 4.0

    def output_shape(self, *shapes):
        shape = single_input(shapes)
        if len(shape) != 2:
            raise ValueError("LIF expects (time, features)")
        if not 0 <= self.decay <= 1 or any(
            not isfinite(x) or x <= 0 for x in (self.threshold, self.slope)
        ):
            raise ValueError(
                "LIF needs decay in [0, 1] and positive finite threshold and slope"
            )
        return shape

    def _simulate(self, x):
        voltage = np.zeros_like(x[:, 0])
        for current in x.swapaxes(0, 1):
            voltage = self.decay * voltage + current
            excess = voltage - self.threshold
            spike = (excess >= 0).astype(float)
            yield spike, excess
            voltage = voltage - self.threshold * spike

    def forward(self, inputs, params):
        return np.stack([spike for spike, _ in self._simulate(inputs[0])], axis=1)

    def feedback(self, inputs, params, delta):
        # Use the derivative of sigmoid(slope * excess) for both output and reset.
        excess = np.stack([v for _, v in self._simulate(inputs[0])], axis=1)
        derivative = self.slope * 0.25 * (1 - np.tanh(self.slope * 0.5 * excess) ** 2)
        gradients = np.empty_like(delta)
        carry = 0.0
        for t in reversed(range(delta.shape[1])):
            gradients[:, t] = carry + (delta[:, t] - self.threshold * carry) * derivative[:, t]
            carry = self.decay * gradients[:, t]
        return (gradients,)
