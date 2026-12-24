"""Function-preserving widening for unshared dense chains."""

from dataclasses import replace

import numpy as np

from ..core.config import check_count
from ..core.graph import Plan
from ..layers.base import BoundLayer
from ..layers.dense import Dense
from .latent import expand


def widen(
    plan: Plan, layers: tuple[BoundLayer, ...], index: int, width: int, rng: np.random.Generator
) -> Plan:
    """Resize bound parameters and return the updated static shapes."""
    if (
        plan.inputs != 1
        or any(
            type(layer.operation) is not Dense or parents != (i,) or len(layer.shape) != 1
            for i, (parents, layer) in enumerate(zip(plan.parents, layers, strict=True))
        )
        or len(plan.groups) != len(layers)
    ):
        raise ValueError("Growth requires an unshared vector dense chain")
    check_count("index", index, 0)
    if index >= len(layers):
        raise ValueError("Choose the input or a hidden width")
    old = plan.shapes[index][-1]
    check_count("width", width, old + 1)
    receiver = layers[index]
    w = np.pad(receiver.W, ((0, width - old), (0, 0)))
    if index:
        source = layers[index - 1]
        if source.activation in ("softmax", "log_softmax"):
            raise ValueError("Widening a softmax axis would change the existing features")
        spec = replace(source.spec, units=width)
        latent = expand(source.latent, spec)
        fan_in = source.W.shape[0]
        limit = np.sqrt(6 / (fan_in + width))
        new_w = np.pad(source.W, ((0, 0), (0, width - old)))
        new_b = None if source.b is None else np.pad(source.b, (0, width - old))
        if index == 1:
            new_w[:, old:] = rng.uniform(-limit, limit, (fan_in, width - old))
        elif new_b is not None:
            # Avoid new residuals feeding back onto moving hidden states.
            new_b[old:] = rng.uniform(-limit, limit, width - old)
        source.W, source.b, source.spec, source.latent = new_w, new_b, spec, latent
        source.shape = (width,)
        source.operation = Dense(spec)
    receiver.W = w
    shapes = list(plan.shapes)
    shapes[index] = (width,)
    return replace(plan, shapes=tuple(shapes))
