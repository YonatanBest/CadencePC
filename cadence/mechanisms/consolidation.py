"""Data-free exact folding for supported graph interfaces."""

from collections.abc import Collection, Sequence
from math import isfinite

import numpy as np

from ..core.graph import Plan
from ..core.numpy import Array, rows
from ..layers.base import BoundLayer
from ..layers.convolution import Convolution, SeparableConv2D
from ..layers.dense import Dense
from ..operations.tensor import Flatten


def interfaces(plan: Plan, layers: Sequence[BoundLayer]) -> dict[int, tuple[int, ...]]:
    """Identify exact changes of coordinates. An empty receiver tuple means self-fold."""
    shared = {i for group in plan.groups if len(group) > 1 for i in group}
    affine = {
        i
        for i, layer in enumerate(layers)
        if i not in shared
        and (
            type(layer.operation) is Dense
            or (
                isinstance(layer.operation, Convolution)
                and not isinstance(layer.operation, SeparableConv2D)
                and layer.operation.groups == 1
            )
        )
    }
    result = {}
    for i, layer in enumerate(layers):
        if layer.latent is None or i in shared:
            continue
        receivers = []
        for j in plan.children[i]:
            # At equilibrium a plain Flatten just groups consecutive channel vectors.
            # Its dense consumers can absorb the same transform at each position.
            if type(layers[j].operation) is Flatten and plan.children[j]:
                receivers.extend(plan.children[j])
            else:
                receivers.append(j)
        if receivers and all(j in affine for j in receivers):
            result[i] = tuple(receivers)
        elif i in affine and layer.activation == "linear":
            result[i] = ()
    return result


def _matrix(layers: Sequence[BoundLayer], i: int, receivers: tuple[int, ...], xp=np) -> Array:
    """Use one joint proposal for every consumer of the same source."""
    if not receivers:
        layer = layers[i]
        w = rows(layer.W)
        return (w if layer.b is None else xp.vstack((w, layer.b))).T
    parts = []
    channels = layers[i].shape[-1]
    for j in receivers:
        w = layers[j].W
        blocks = w.reshape(-1, channels, w.shape[-1])
        parts.append(blocks.swapaxes(0, 1).reshape(channels, -1))
    return parts[0] if len(parts) == 1 else xp.concatenate(parts, axis=1)


def _assign(
    layers: Sequence[BoundLayer], i: int, receivers: tuple[int, ...], a: Array, xp=np
) -> None:
    if not xp.isfinite(a).all():
        raise FloatingPointError("Nonfinite receiving weights")
    if not receivers:
        layer = layers[i]
        w = a.T
        if layer.b is not None:
            w, layer.b = w[:-1], w[-1]
        layer.W = w.reshape(layer.W.shape)
        return
    offset = 0
    for j in receivers:
        w = layers[j].W
        end = offset + (w.size if xp is np else w.numel()) // a.shape[0]
        blocks = a[:, offset:end].reshape(a.shape[0], -1, w.shape[-1])
        layers[j].W = blocks.swapaxes(0, 1).reshape(w.shape)
        offset = end


def fold(
    plan: Plan,
    layers: Sequence[BoundLayer],
    fraction: float,
    indices: Collection[int],
    *,
    adaptive: bool = False,
    xp=np,
) -> None:
    """Preserve V^-1 A, including the transposed linear output pair."""
    if not fraction:
        return
    eligible = interfaces(plan, layers)
    for i, layer in enumerate(layers):
        if layer.latent is None or i not in indices:
            continue
        if i not in eligible:
            raise ValueError(f"No exact consolidation for {plan.names[plan.inputs + i]!r}")
        receivers = eligible[i]
        a = _matrix(layers, i, receivers, xp)
        effective = layer.latent.solve(a, transpose=not receivers)
        applied = fraction
        if adaptive:
            # One fraction for the entire interface keeps all branches equivalent.
            cfg = layer.learning
            relative = float(xp.linalg.norm(effective - a)) / (
                float(xp.linalg.norm(a)) + cfg.epsilon
            )
            if not isfinite(relative):
                raise FloatingPointError("Nonfinite consolidation proposal")
            tau = cfg.tau * layer.stats.control_scale
            applied = fraction * (tau / (tau + relative))
        _assign(layers, i, receivers, (1 - applied) * a + applied * effective, xp)
        layer.latent = layer.latent.scaled(1 - applied)
        layer.stats.last_consolidation_fraction = applied
