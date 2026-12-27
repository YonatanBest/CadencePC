"""Constrained diagonal gains and paired transfer for local PyTorch updates."""

import torch


@torch.no_grad()
def project_gain(gain, step):
    """Center the proposed displacement and restrict its L2 radius to 0.5."""
    delta = gain - 1 - step
    delta = delta - delta.mean()
    gain.copy_(1 + delta / (delta.norm() / 0.5).clamp_min(1))


@torch.no_grad()
def transfer_gain(gain, weight):
    """Move gain into the outgoing linear weight, preserving the effective map."""
    # nn.Linear stores the outgoing matrix transposed.
    tau = 0.01 * ((gain - 1).norm() / 0.5).clamp(max=1)
    new = gain + tau * (1 - gain)
    weight.mul_(new / gain)
    gain.copy_(new)
