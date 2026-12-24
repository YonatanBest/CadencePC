"""Local task updates. No differentiation through the state solver."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite, sqrt

import numpy as np

from ..layers.base import BoundLayer
from ..mechanisms.latent import Factors, squared
from ..operations.activations import activation_product
from ..optimizers import Optimizer, _begin_step
from .energy import mean_energy
from .inference import Inference
from .numpy import Array, rows


def _rate(
    response: Array,
    error: Array,
    fraction: float,
    gradient_norm: float,
    max_move: float,
    epsilon: float,
    penalty_slope: float = 0.0,
    penalty_curvature: float = 0.0,
) -> float:
    dot = float(np.sum(error * response)) - penalty_slope
    norm2 = squared(response) + penalty_curvature
    if not all(map(isfinite, (dot, norm2, gradient_norm, max_move))):
        raise FloatingPointError("Nonfinite local step estimate")
    if min(dot, norm2, gradient_norm) <= 0:
        return 0.0
    return min(
        fraction * dot / (norm2 + epsilon),
        max_move / (gradient_norm + epsilon),
        1 / sqrt(epsilon),
    )


def update_task(
    layer: BoundLayer,
    result: Inference,
    group: tuple[int, ...],
    optimizer: Optimizer | None = None,
) -> None:
    """Take one local step, summing gradients from every use of a tied parameter."""
    plan, states = result.plan, result.states
    n = len(states[0])

    def gather(values: tuple[Array, ...], indices: tuple[int, ...]) -> Array:
        if len(indices) == 1:
            return values[indices[0]]
        return np.concatenate([values[j] for j in indices], axis=0)

    inputs = tuple(
        gather(states, edges) for edges in zip(*(plan.parents[i] for i in group), strict=True)
    )
    z = gather(states, tuple(plan.inputs + i for i in group))
    error = gather(result.errors, group)
    delta = gather(result.deltas, group)
    cfg, op = layer.learning, layer.latent
    adaptive = cfg.adaptive_w_lr or (op is not None and cfg.adaptive_v_lr)
    scale = 1 + layer.stats.progress if cfg.adaptive_controls else 1.0
    tau = cfg.tau * scale
    # Normalize by examples only. Spatial positions and shared uses contribute sums.
    params = layer.params
    grads = layer.operation.parameter_gradients(inputs, params, delta)
    if grads.keys() != params.keys() or any(
        grads[key].shape != p.shape for key, p in params.items()
    ):
        raise ValueError(f"Invalid parameter gradients for {layer.operation}")
    step = {key: g / n for key, g in grads.items()}
    # Apply penalties to weight arrays, excluding biases, normalization vectors,
    # and the separately constrained latent operator.
    weights = [k for k, p in params.items() if p.ndim >= 2]

    def penalty(values):
        if not cfg.l1 and not cfg.l2:
            return 0.0
        return sum(
            cfg.l1 * float(np.abs(values[k]).sum()) + 0.5 * cfg.l2 * squared(values[k])
            for k in weights
        )

    penalty_slope = penalty_curvature = 0.0
    derivatives = {}
    if cfg.l1 or cfg.l2:
        for k in weights:
            derivative = cfg.l1 * np.sign(params[k]) + cfg.l2 * params[k]
            step[k] = step[k] - derivative
            derivatives[k] = derivative
    proposal = _begin_step(optimizer, layer)
    if proposal and cfg.w_lr:
        step = proposal.task(params, step)
    for k, derivative in derivatives.items():
        penalty_slope += n * float(np.sum(derivative * step[k]))
        penalty_curvature += n * cfg.l2 * squared(step[k])
    w_norm = sqrt(sum(squared(g) for g in step.values()))
    source, drive = z, error
    before = mean_energy(error, n)
    if layer.loss is not None:
        values, drive, source = layer.loss.readout(layer.forward(*inputs), z, op)
        before = float(values.sum()) / n
    direction = (
        op.direction(rows(source), rows(drive), n, proposal.latent if proposal else None)
        if op is not None and cfg.v_lr
        else None
    )
    before += penalty(params)
    v_norm = direction.norm if direction is not None else 0.0
    if not all(map(isfinite, (w_norm, v_norm, before))):
        raise FloatingPointError("Nonfinite task gradient or energy")
    stats = replace(
        layer.stats,
        w_grad_norm=w_norm,
        v_grad_norm=v_norm,
        energy_before=before,
        energy_after=before,
        control_scale=scale,
        transfer_rate=0.0,
        transfer_proposal=0.0,
        w_lr=0.0,
        v_lr=0.0,
        halvings=0,
    )
    w_lr = cfg.w_lr if params else 0.0
    v_lr = cfg.v_lr if v_norm else 0.0
    if w_lr and cfg.adaptive_w_lr:
        raw = layer.raw(*inputs)
        h = layer.activate(raw)
        response = layer.operation.parameter_response(inputs, params, step)
        if response.shape != error.shape:
            raise ValueError(f"Invalid parameter response for {layer.operation}")
        magnitude = sqrt(sum(squared(p) for p in params.values()))
        w_lr = _rate(
            activation_product(layer.activation, raw, h, response, transpose=False),
            drive,
            cfg.q_w * scale,
            w_norm,
            tau * (magnitude or 1.0),
            cfg.epsilon,
            penalty_slope,
            penalty_curvature,
        )
    if v_lr and cfg.adaptive_v_lr:
        v_lr = _rate(
            direction.response.reshape(error.shape),
            drive,
            cfg.q_v * scale,
            v_norm,
            tau * layer.spec.radius,
            cfg.epsilon,
        )

    # Clip the applied gradient of each group independently. Keep the unscaled
    # norms for diagnostics. Weight decay bypasses gradient clipping.
    w_scale = cfg.clip_norm / w_norm if cfg.clip_norm and w_norm > cfg.clip_norm else 1.0
    v_scale = cfg.clip_norm / v_norm if cfg.clip_norm and v_norm > cfg.clip_norm else 1.0
    if w_scale != 1:
        step = {k: w_scale * g for k, g in step.items()}
    if cfg.weight_decay:
        for k in weights:
            step[k] = step[k] - cfg.weight_decay * params[k]

    # The nonlinear prediction and rank projection must be tested together.
    for k in range(1 + (cfg.max_halvings if adaptive else 0)):
        stats.halvings = k
        wr, vr = w_lr / 2**k, v_lr / 2**k
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                trial = {key: p + wr * step[key] for key, p in params.items()}
                candidate = op
                if vr:
                    candidate = direction.trial(vr * v_scale).project(layer.spec.radius)
                    if (
                        cfg.adaptive_v_lr
                        and isinstance(candidate, Factors)
                        and candidate.distance(op) > tau * layer.spec.radius + cfg.epsilon
                    ):
                        continue
                h = layer.forward(*inputs, params=trial)
                if layer.loss is None:
                    transformed = (
                        z if candidate is None else candidate.apply(rows(z)).reshape(z.shape)
                    )
                    after = mean_energy(transformed - h, n)
                else:
                    values, _, _ = layer.loss.readout(h, z, candidate)
                    after = float(values.sum()) / n
                after += penalty(trial)
                if not isfinite(after) or not all(np.isfinite(p).all() for p in trial.values()):
                    raise FloatingPointError("Nonfinite task step")
        except (FloatingPointError, np.linalg.LinAlgError):
            if not adaptive:
                raise
            stats.nonfinite_trials += 1
            continue
        if adaptive and after > before:
            continue
        layer.params, layer.latent = trial, candidate
        if proposal:
            layer.optimizer_state = proposal.state
        stats.w_lr, stats.v_lr, stats.energy_after = wr, vr, after
        signal = (before - after) / (before + cfg.epsilon) / 2**k
        break
    else:
        stats.rejected_updates += 1
        signal = -1.0

    if adaptive and cfg.adaptive_controls:
        stats.progress = max(-0.5, min(1.0, 0.9 * stats.progress + 0.1 * signal))
    layer.stats = stats
