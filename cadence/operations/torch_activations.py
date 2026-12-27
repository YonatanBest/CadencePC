"""Torch activations shared by graph operations and composed neural modules."""

import torch
from torch import nn
from torch.nn import functional as F

from ..core.config import ACTIVATIONS


def activation(name, x):
    if name not in ACTIVATIONS or name == "auto":
        raise ValueError(f"Unknown activation {name!r}")
    if name == "linear":
        return x
    if name in ("softmax", "log_softmax"):
        return getattr(F, name)(x, dim=-1)
    name = {"hard_sigmoid": "hardsigmoid", "hard_swish": "hardswish", "swish": "silu"}.get(
        name, name
    )
    return getattr(F, name)(x)


class Activation(nn.Module):
    """Use a named Cadence activation inside a PyTorch sequence."""

    def __init__(self, name):
        super().__init__()
        self.name = name

    def forward(self, x):
        return activation(self.name, x)


def relu_change(base, shift):
    """Return ReLU(base + shift) - ReLU(base) and the new gate without cancellation."""
    change = torch.maximum(shift + base.clamp_max(0), -base.relu())
    return change, base + shift > 0
