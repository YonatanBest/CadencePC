"""Rotary position encoding for projected PyTorch attention heads."""

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """Rotate adjacent feature pairs within each head of a (batch, time, width) tensor."""

    def __init__(self, head_dim, context):
        super().__init__()
        if head_dim < 2 or head_dim % 2:
            raise ValueError("Rotary encoding needs an even head dimension")
        self.head_dim = head_dim
        rates = 10000 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(context, dtype=torch.float32), rates)[:, None, :]
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

    def forward(self, x, *, inverse=False):
        b, t, d = x.shape
        if t > len(self.cosine) or d % self.head_dim:
            raise ValueError("Incompatible context length or head dimension")
        a, b_part = x.reshape(b, t, d // self.head_dim, self.head_dim // 2, 2).unbind(-1)
        cos = self.cosine[:t].to(x.dtype)
        sin = self.sine[:t].to(x.dtype)
        if inverse:
            sin = -sin
        return torch.stack((a * cos - b_part * sin, a * sin + b_part * cos), -1).reshape_as(x)
