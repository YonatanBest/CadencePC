"""Long short-term memory with shared gates across timesteps."""

from dataclasses import dataclass

import numpy as np

from ..core.config import check_count
from ..core.torch import TorchOperation


@dataclass(frozen=True)
class LSTM(TorchOperation):
    """Supply a sequence and optionally both initial hidden and memory states."""

    units: int
    return_sequences: bool = True

    def output_shape(self, *shapes):
        check_count("units", self.units)
        if not shapes or len(shapes[0]) != 2:
            raise ValueError("LSTM expects (time, features)")
        if shapes[1:] not in ((), ((self.units,), (self.units,))):
            raise ValueError("Supply both hidden and memory states with the cell width")
        return (shapes[0][0], self.units) if self.return_sequences else (self.units,)

    def initialize(self, rng, sequence, *states):
        width = sequence[-1] + self.units
        limit = np.sqrt(6 / (width + self.units))
        bias = np.zeros(4 * self.units)
        bias[: self.units] = 1.0  # forget gate
        return {
            "W": rng.uniform(-limit, limit, (width, 4 * self.units)),
            "b": bias,
        }

    def compute(self, inputs, params):
        import torch

        x = inputs[0]
        if len(inputs) == 3:
            h, c = inputs[1:]
        else:
            h = c = x.new_zeros((len(x), self.units))
        sequence = []
        for step in x.unbind(dim=1):
            gates = torch.cat((step, h), dim=-1) @ params["W"] + params["b"]
            forget, update, output, candidate = gates.chunk(4, dim=-1)
            c = forget.sigmoid() * c + update.sigmoid() * candidate.tanh()
            h = output.sigmoid() * c.tanh()
            sequence.append(h)
        return torch.stack(sequence, dim=1) if self.return_sequences else h
