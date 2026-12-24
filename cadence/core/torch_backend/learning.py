"""Layer-local task updates using the final (detached) inference snapshot."""

from dataclasses import replace
from math import isfinite, sqrt

import torch

from ...optimizers import _begin_step
from ..numpy import rows
from .inference import readout
from .operations import product


def norm(params):
    return sum(p.square().sum() for p in params.values()).sqrt()


def rate(response, drive, fraction, gradient, budget, eps, slope=0.0, curvature=0.0):
    dot = (drive * response).sum() - slope
    squared = response.square().sum() + curvature
    candidate = fraction * dot.clamp_min(0) / (squared + eps)
    bounded = torch.minimum(candidate, budget / (gradient + eps)).clamp_max(1 / sqrt(eps))
    return torch.where((gradient > 0) & (squared > 0), bounded, 0.0)


@torch.no_grad()
def update(layer, result, group, optimizer=None):
    plan, states = result.plan, result.states
    n = len(states[0])

    def gather(values, indices):
        return (
            values[indices[0]] if len(indices) == 1 else torch.cat([values[j] for j in indices])
        )

    inputs = tuple(
        gather(states, edges) for edges in zip(*(plan.parents[i] for i in group), strict=True)
    )
    z = gather(states, tuple(plan.inputs + i for i in group))
    error, delta = gather(result.errors, group), gather(result.deltas, group)
    cfg, op, params = layer.learning, layer.latent, layer.params
    adaptive = cfg.adaptive_w_lr or (op is not None and cfg.adaptive_v_lr)
    scale = 1 + layer.stats.progress if cfg.adaptive_controls else 1.0
    tau = cfg.tau * scale
    stats = replace(layer.stats, control_scale=scale, w_lr=0.0, v_lr=0.0, halvings=0)
    layer.stats = stats
    if not params and op is None:
        values = (
            readout(layer.loss, layer.forward(*inputs), z, None)[0]
            if layer.loss
            else 0.5 * error.square()
        )
        stats.energy_before = stats.energy_after = float(values.sum() / n)
        return

    raw = layer.raw(*inputs)
    h = layer.activate(raw)
    if layer.loss is None:
        before, drive, source = error.square().sum() / (2 * n), error, z
    else:
        values, drive, source = readout(layer.loss, h, z, op)
        before = values.sum() / n
    step = {k: g / n for k, g in layer.parameter_gradients(inputs, delta).items()}
    weights = [k for k, p in params.items() if p.ndim >= 2]

    def penalty(ps):
        if not cfg.l1 and not cfg.l2:
            return 0.0
        return sum(
            cfg.l1 * ps[k].abs().sum() + 0.5 * cfg.l2 * ps[k].square().sum() for k in weights
        )

    slope = curvature = 0.0
    derivatives = {}
    if cfg.l1 or cfg.l2:
        before = before + penalty(params)
        for k in weights:
            derivative = cfg.l1 * params[k].sign() + cfg.l2 * params[k]
            step[k] = step[k] - derivative
            derivatives[k] = derivative
    proposal = _begin_step(optimizer, layer)
    if proposal and cfg.w_lr:
        step = proposal.task(params, step)
    for k, derivative in derivatives.items():
        slope = slope + n * (derivative * step[k]).sum()
        curvature = curvature + n * cfg.l2 * step[k].square().sum()

    zero = z.new_zeros(())
    wn = norm(step) if step else zero
    wr = z.new_tensor(cfg.w_lr if params else 0.0)
    if params and cfg.w_lr and cfg.adaptive_w_lr:
        response = layer.parameter_response(inputs, step)
        magnitude = norm(params)
        wr = rate(
            product(layer.activation, raw, h, response, transpose=False),
            drive,
            cfg.q_w * scale,
            wn,
            tau * torch.where(magnitude > 0, magnitude, 1.0),
            cfg.epsilon,
            slope,
            curvature,
        )
    vn = vr = zero
    if op is not None and cfg.v_lr:
        vn, response, trial_v = op.direction(
            rows(source), rows(drive), n, proposal.latent if proposal else None
        )
        vr = (
            rate(
                response.reshape_as(error),
                drive,
                cfg.q_v * scale,
                vn,
                tau * layer.spec.radius,
                cfg.epsilon,
            )
            if cfg.adaptive_v_lr
            else torch.where(vn > 0, vn.new_tensor(cfg.v_lr), zero)
        )

    wn_value, vn_value, start, w_lr, v_lr = torch.stack((wn, vn, before, wr, vr)).tolist()
    if not all(map(isfinite, (wn_value, vn_value, start, w_lr, v_lr))):
        raise FloatingPointError("Nonfinite local gradient, objective or learning rate")
    if proposal and proposal.state:
        buffers = (buf for _, state in proposal.state.values() for buf in state)
        if not torch.stack([torch.isfinite(buf).all() for buf in buffers]).all():
            raise FloatingPointError("Nonfinite optimizer state")
    stats.w_grad_norm, stats.v_grad_norm = wn_value, vn_value
    stats.energy_before = stats.energy_after = start
    if cfg.clip_norm and wn_value > cfg.clip_norm:
        step = {k: p * (cfg.clip_norm / wn_value) for k, p in step.items()}
    v_scale = cfg.clip_norm / vn_value if cfg.clip_norm and vn_value > cfg.clip_norm else 1.0
    if cfg.weight_decay:
        for k in weights:
            step[k] = step[k] - cfg.weight_decay * params[k]

    for k in range(1 + (cfg.max_halvings if adaptive else 0)):
        stats.halvings = k
        w_rate, v_rate = w_lr / 2**k, v_lr / 2**k
        trial = {key: torch.add(p, step[key], alpha=w_rate) for key, p in params.items()}
        candidate = op
        if v_rate:
            candidate = trial_v(v_rate * v_scale).project()
            if cfg.adaptive_v_lr and candidate.rank is not None:
                distance = torch.linalg.vector_norm(candidate.correction() - op.correction())
                if distance > tau * layer.spec.radius + cfg.epsilon:
                    continue
        predicted = layer.forward(*inputs, params=trial)
        if layer.loss is not None:
            values, _, _ = readout(layer.loss, predicted, z, candidate)
            after = values.sum() / n
        else:
            transformed = z if candidate is None else candidate.apply(z)
            after = (transformed - predicted).square().sum() / (2 * n)
        finite = torch.isfinite(after)
        for p in trial.values():
            finite = finite & torch.isfinite(p).all()
        end = float(torch.where(finite, after + penalty(trial), torch.inf))
        if not isfinite(end):
            if not adaptive:
                raise FloatingPointError("Nonfinite task step")
            stats.nonfinite_trials += 1
            continue
        if adaptive and end > start:
            continue
        layer.params, layer.latent = trial, candidate
        if proposal:
            layer.optimizer_state = proposal.state
        stats.w_lr, stats.v_lr, stats.energy_after = w_rate, v_rate, end
        signal = (start - end) / (start + cfg.epsilon) / 2**k
        break
    else:
        stats.rejected_updates += 1
        signal = -1.0
    if adaptive and cfg.adaptive_controls:
        stats.progress = max(-0.5, min(1.0, 0.9 * stats.progress + 0.1 * signal))
