"""A recurrent sequence as one locally differentiable prediction."""

from dataclasses import dataclass

import numpy as np

from ..core.config import check_count
from ..core.torch import TorchOperation


@dataclass(frozen=True)
class RNN(TorchOperation):
    """Tanh recurrent network. Optional second parent supplies the initial state."""

    units: int
    return_sequences: bool = True

    def output_shape(self, *shapes):
        check_count("units", self.units)
        if not shapes or len(shapes[0]) != 2:
            raise ValueError("RNN expects (time, features)")
        if shapes[1:] not in ((), ((self.units,),)):
            raise ValueError("Initial hidden state must match the cell width")
        return (shapes[0][0], self.units) if self.return_sequences else (self.units,)

    def initialize(self, rng, sequence, *states):
        width = sequence[-1] + self.units
        limit = np.sqrt(6 / (width + self.units))
        return {
            "W": rng.uniform(-limit, limit, (width, self.units)),
            "b": np.zeros(self.units),
        }

    def compute(self, inputs, params):
        import torch

        x = inputs[0]
        h = inputs[1] if len(inputs) > 1 else x.new_zeros((len(x), self.units))
        sequence = []
        for step in x.unbind(dim=1):
            h = torch.tanh(torch.cat((step, h), dim=-1) @ params["W"] + params["b"])
            sequence.append(h)
        return torch.stack(sequence, dim=1) if self.return_sequences else h
