"""Local graph residuals, activation deltas and per-example objectives."""

from __future__ import annotations

import numpy as np

from ..layers.base import BoundLayer
from ..operations.activations import activation_product
from .graph import Plan
from .numpy import Array


def signals(plan: Plan, layers: tuple[BoundLayer, ...], states: list[Array]):
    errors, deltas = [], []
    energy = np.zeros(len(states[0]))
    for i, layer in enumerate(layers):
        raw = layer.raw(*plan.arguments(states, i))
        h = layer.activate(raw)
        z = states[plan.inputs + i]
        error = layer.transform(z) - h
        if layer.loss is None:
            drive = error
            energy += example_energies((error,))
        else:
            values, drive, _ = layer.loss.readout(h, z, layer.latent)
            energy += values
        errors.append(error)
        deltas.append(activation_product(layer.activation, raw, h, drive))
    return tuple(errors), tuple(deltas), energy


def example_energies(errors: tuple[Array, ...]) -> Array:
    return 0.5 * sum(np.sum((e * e).reshape(len(e), -1), axis=1) for e in errors)


def mean_energy(error: Array, batch_size: int) -> float:
    """Sum positions and tied uses. Average only over the original examples."""
    return float(np.sum(error * error)) / (2 * batch_size)
