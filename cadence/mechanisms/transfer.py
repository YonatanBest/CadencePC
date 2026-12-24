"""Transfer latent corrections after learning."""

from collections.abc import Sequence
from math import sqrt

import numpy as np

from ..core.graph import Plan
from ..core.numpy import Array, rows
from ..layers.base import BoundLayer
from .consolidation import _assign, _matrix, interfaces
from .consolidation import fold as fold  # Compatibility with cadence.transfer.fold


def transfer(plan: Plan, layers: Sequence[BoundLayer], states: tuple[Array, ...]) -> None:
    """Update compatible interfaces in topological order."""
    eligible = interfaces(plan, layers)
    for i, layer in enumerate(layers):
        cfg, op, stats = layer.transfer, layer.latent, layer.stats
        stats.transfer_rate = stats.transfer_proposal = 0.0
        if op is None or not cfg.enabled or not cfg.rate or i not in eligible:
            continue
        receivers = eligible[i]
        output = not receivers
        a = _matrix(layers, i, receivers)
        epsilon = layer.learning.epsilon
        z = rows(states[plan.inputs + i])
        s = op.apply(z, transpose=output)
        scale = max(float(np.max(np.abs(s))), sqrt(epsilon))
        s, z = s / scale, z / scale
        denominator = (sqrt(epsilon) / scale) ** 2 + float(np.sum(s * s))
        da, move = op.pair(s, z, a, denominator, output)
        weight_scale = max(float(np.max(np.abs(a))), epsilon)
        relative = float(
            np.linalg.norm(da / weight_scale)
            / (np.linalg.norm(a / weight_scale) + epsilon / weight_scale)
        )
        if not np.isfinite(relative):
            raise FloatingPointError("Nonfinite transfer proposal")
        tau = layer.learning.tau * stats.control_scale
        rate = cfg.lambda_max * tau / (tau + relative) if cfg.adaptive else cfg.rate
        proposed = move(rate)
        if not all(np.isfinite(p).all() for p in proposed.parameters):
            raise FloatingPointError("Nonfinite paired correction")
        _assign(layers, i, receivers, a + rate * da)
        layer.latent = proposed
        stats.transfer_rate, stats.transfer_proposal = rate, relative
