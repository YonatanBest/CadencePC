"""Adaptive local learning for CadencePC predictors with local transformations."""

import torch

from ...mechanisms.gains import project_gain, transfer_gain
from .local_transform import LocalTransform


class CadencePC:
    """Train a predictor exposing groups(), local_directions() and transfer_pairs().

    Each parameter belongs to one group. The model chooses its relaxation
    method and identifies linear weights eligible for paired gain transfer.
    """

    def __init__(self, model, lr=0.03, gain_lr=0.003):
        self.model = model
        self.lr, self.gain_lr = lr, gain_lr
        self.groups = tuple(tuple(group) for group in model.groups())
        self.momentum = {p: torch.zeros_like(p) for group in self.groups for p in group}
        self.stats = {}

    def rate(self, key, norm, base):
        square = norm.square()
        if key not in self.stats:
            self.stats[key] = square
        else:
            self.stats[key].lerp_(square, 0.05)
        ratio = (self.stats[key].sqrt() + 1e-9) / (norm + 1e-9)
        return base * ratio.sqrt().clamp(0.5, 2)

    @torch.no_grad()
    def update(self, directions, gains):
        for i, (params, grads) in enumerate(zip(self.groups, directions, strict=True)):
            norm = torch.stack([g.norm() for g in grads]).norm()
            eta = self.rate(i, norm, self.lr)
            scale = norm.clamp_min(1).reciprocal()
            for p, g in zip(params, grads, strict=True):
                buf = self.momentum[p]
                buf.mul_(0.9).addcmul_(g, scale)
                p.addcmul_(buf, eta)
        for v, grad in gains:
            if isinstance(v, LocalTransform):
                norm = torch.stack([g.norm() for g in grad]).norm()
                eta = self.rate(v, norm, self.gain_lr)
                v.update(grad, eta / norm.clamp_min(1))
                continue
            grad = grad - grad.mean()
            norm = grad.norm()
            eta = self.rate(v, norm, self.gain_lr)
            project_gain(v, eta * grad / norm.clamp_min(1))
        for gain, weight in self.model.transfer_pairs():
            transfer_gain(gain, weight)

    @torch.inference_mode()
    def step(self, x, y):
        """Train on one batch and return the round count and largest residual."""
        directions, gains, rounds, residual = self.model.local_directions(x, y)
        if not torch.isfinite(residual):
            raise FloatingPointError("Non-finite PC residual before learning")
        self.update(directions, gains)
        return rounds, residual
