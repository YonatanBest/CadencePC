"""Trainable V at the boundary of a LocalGraph state."""

import torch
from torch import nn

from ..config import Layer
from .latent import Latent


class LocalTransform(nn.Module):
    """A last-axis V = I + D, updated by CadencePC separately from predictor weights.

    Pass this module as the state's gain. Its buffers take part in device moves
    and checkpoints. Calling the module maps a prediction into state coordinates.
    """

    def __init__(
        self,
        units,
        *,
        structure="diagonal",
        radius=0.5,
        block_size=4,
        rank=None,
        rank_budget=0.5,
        rank_energy=0.99,
    ):
        super().__init__()
        self.spec = Layer(
            units,
            structure=structure,
            radius=radius,
            block_size=block_size,
            rank=rank,
            rank_budget=rank_budget,
            rank_energy=rank_energy,
        )
        mask = None
        if structure == "block":
            ids = torch.arange(units) // block_size
            mask = ids[:, None] == ids[None, :]
        self.register_buffer("mask", mask, persistent=False)
        if rank is None:
            shape = (units,) if structure == "diagonal" else (units, units)
            self.register_buffer("delta", torch.zeros(shape))
        else:
            # Reserve the SVD budget so a rank change never invalidates a checkpoint
            # or a reference held by the optimizer. Unused columns stay zero.
            width = max(1, int(units * rank_budget / 2)) if rank == "auto" else rank
            self.register_buffer("left", torch.zeros(units, width))
            self.register_buffer("right", torch.zeros(units, width))
            if rank != "auto":
                nn.init.orthogonal_(self.left)

    def latent(self):
        params = (self.delta,) if self.spec.rank is None else (self.left, self.right)
        return Latent(self.spec, params, self.mask)

    def inverse(self):
        """Return a reusable row-vector inverse, keeping low-rank factors compact."""
        v = self.latent()
        if v.rank is not None:
            u, w = v.parameters
            params = (-v.solve(u), w)
        elif v.diagonal:
            params = (-self.delta / (1 + self.delta),)
        else:
            params = (-v.solve(self.delta),)
        return Latent(self.spec, params, self.mask)

    def forward(self, prediction):
        return self.inverse().apply(prediction)

    def gradients(self, z, error, count):
        v = self.latent()
        if self.spec.rank not in (None, "auto"):
            return v.factor_gradients(z, error, count)
        return (v.correction_gradient(z, error, count),)

    @torch.no_grad()
    def update(self, gradients, step):
        v = self.latent()
        if self.spec.rank == "auto":
            candidate = v._truncate(v.correction() - step * gradients[0])
            for param, part in zip(v.parameters, candidate.parameters, strict=True):
                param.zero_()
                param[:, : part.size(1)].copy_(part)
        else:
            for param, grad in zip(v.parameters, gradients, strict=True):
                param.sub_(step * grad)
        v.project_in_place()
