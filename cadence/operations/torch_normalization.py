"""PyTorch normalization for predictors that use forward-mode derivatives."""

import torch
from torch import nn


def rms_norm(x, epsilon):
    """Normalize the final axis without centering or applying a learned scale."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon)


class RMSNorm(nn.Module):
    """Explicit operations also support forward-mode differentiation on PyTorch 2.2."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return self.weight * rms_norm(x, torch.finfo(x.dtype).eps)
