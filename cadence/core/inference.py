"""Synchronous local state relaxation with independent stopping per example."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np

from ..layers.base import BoundLayer
from .config import InferenceConfig
from .energy import signals
from .graph import Plan
from .numpy import Array


@dataclass(frozen=True)
class Inference:
    """A pre-update snapshot. Energy is the batch mean from t=0 onward."""

    states: tuple[Array, ...]
    errors: tuple[Array, ...]
    deltas: tuple[Array, ...]
    energy: Array
    steps: np.ndarray
    plan: Plan
    example_energies: Array

    def state(self, name: str) -> Array:
        """Look up an input or inferred tensor by its graph name."""
        return self.states[self.plan.names.index(name)]

    def error(self, name: str) -> Array:
        """Look up a predicted state's local error by name."""
        return self.errors[self.plan.names[self.plan.inputs :].index(name)]

    @property
    def outputs(self) -> dict[str, Array]:
        return {self.plan.names[j]: self.states[j] for j in self.plan.outputs}

    @property
    def output(self) -> Array | dict[str, Array]:
        return self.plan.readout(self.states)


def _gradients(
    plan: Plan,
    layers: tuple[BoundLayer, ...],
    states: list[Array],
    errors: tuple[Array, ...],
    deltas: tuple[Array, ...],
    free: tuple[int, ...],
) -> list[Array]:
    # Each edge contributes once, including repeated inputs such as Multiply(x, x).
    gradients = {
        j: layers[j - plan.inputs].transform(errors[j - plan.inputs], transpose=True)
        for j in free
    }
    for i, edges in enumerate(plan.parents):
        if any(j in gradients for j in edges):
            feedback = layers[i].feedback(plan.arguments(states, i), deltas[i])
            for j, g in zip(edges, feedback, strict=True):
                if j in gradients:
                    gradients[j] = gradients[j] - g
    return [gradients[j] for j in free]


def _initialize(
    plan: Plan,
    layers: tuple[BoundLayer, ...],
    fixed: dict[int, Array],
    cfg: InferenceConfig,
    rng: np.random.Generator,
) -> list[Array]:
    how = cfg.init
    if how == "auto":
        how = "forward" if len(fixed) == plan.inputs else "random"
    states = [fixed[j] for j in range(plan.inputs)]
    for i, layer in enumerate(layers):
        j = plan.inputs + i
        shape = (len(states[0]), *layer.shape)
        if j in fixed:
            z = fixed[j]
        elif how == "forward":
            z = layer.forward(*plan.arguments(states, i))
        elif how == "zeros":
            z = np.zeros(shape)
        else:
            z = rng.normal(0, cfg.noise_std, shape)
        states.append(z)
    return states


def _advance(
    plan: Plan,
    layers: tuple[BoundLayer, ...],
    free: tuple[int, ...],
    states: list[Array],
    velocity: list[Array],
    gradients: list[Array],
    energy: Array,
    cfg: InferenceConfig,
    clamped: bool,
) -> tuple[list[Array], list[Array], tuple[Array, ...], tuple[Array, ...], Array]:
    """Step all free states simultaneously. Restart overshooting rows during prediction."""
    moves = [
        cfg.momentum * v - cfg.step_size * g for v, g in zip(velocity, gradients, strict=True)
    ]
    for attempt in range(33):
        trial = states.copy()
        with np.errstate(over="ignore", invalid="ignore"):
            for i, move in zip(free, moves, strict=True):
                trial[i] = states[i] + move
            errors, deltas, proposed = signals(plan, layers, trial)
        bad = ~np.isfinite(proposed)
        if clamped and bad.any():
            raise FloatingPointError("Clamped inference diverged. Reduce step_size.")
        if not clamped:
            bad |= proposed > energy
        if not bad.any():
            return trial, moves, errors, deltas, proposed
        for move, g in zip(moves, gradients, strict=True):
            move[bad] = -(cfg.step_size / (2**attempt)) * g[bad]
    raise FloatingPointError("Free relaxation failed to descend. Reduce step_size.")


def relax(
    plan: Plan,
    layers: tuple[BoundLayer, ...],
    fixed: dict[int, Array],
    cfg: InferenceConfig,
    rng: np.random.Generator,
) -> Inference:
    """Hold all supplied tensors fixed while relaxing the remaining graph states."""
    clamped = len(fixed) > plan.inputs
    free = tuple(j for j in range(plan.inputs, len(plan.names)) if j not in fixed)
    x = fixed[0]
    states = _initialize(plan, layers, fixed, cfg, rng)
    full_layers = layers
    coupled = any(layer.operation.couples_examples for layer in layers)
    errors, deltas, energy = signals(plan, layers, states)
    initial = energy
    if not np.isfinite(initial).all():
        raise FloatingPointError("Nonfinite initial energy")

    steps = np.zeros(len(x), dtype=int)
    active = np.arange(len(x))
    velocity = [np.zeros_like(states[j]) for j in free]
    previous = initial.copy()
    quiet = np.zeros(len(x), dtype=int)
    saved = None
    retired_energy = 0.0
    history = []
    for t in range(cfg.steps + 1):
        steps[active] = t
        history.append((retired_energy + float(energy.sum())) / len(x))
        if not free or t == cfg.steps:
            break
        if cfg.adaptive_t and t % cfg.check_every == 0:
            done = energy <= cfg.tolerance * initial[active] + 1e-12
            if clamped and t:
                # Clamped boundary conditions can impose a positive energy floor.
                prev = previous[active]
                stable = np.abs(prev - energy) <= cfg.tolerance * prev + 1e-12
                quiet[active] = np.where(stable, quiet[active] + 1, 0)
                done |= quiet[active] >= cfg.patience
                previous[active] = energy
            if coupled and not done.all():
                done[:] = False
            if t >= cfg.min_steps and done.any():
                if done.all():
                    break
                if saved is None:
                    saved = [np.empty_like(z) for z in states]
                for dest, z in zip(saved, states, strict=True):
                    dest[active[done]] = z[done]
                retired_energy += float(energy[done].sum())
                keep = ~done
                active, energy = active[keep], energy[keep]
                states = [z[keep] for z in states]
                reduced = []
                for layer in layers:
                    operation = layer.operation.subset(keep)
                    if operation is not layer.operation:
                        layer = copy(layer)
                        layer.operation = operation
                    reduced.append(layer)
                layers = tuple(reduced)
                velocity = [v[keep] for v in velocity]
                errors = tuple(e[keep] for e in errors)
                deltas = tuple(d[keep] for d in deltas)

        gradients = _gradients(plan, layers, states, errors, deltas, free)
        states, velocity, errors, deltas, energy = _advance(
            plan, layers, free, states, velocity, gradients, energy, cfg, clamped
        )

    if saved is not None:
        for dest, z in zip(saved, states, strict=True):
            dest[active] = z
        states = saved
        errors, deltas, energy = signals(plan, full_layers, states)
    return Inference(tuple(states), errors, deltas, np.asarray(history), steps, plan, energy)
