"""Tensor-resident predictive coding. Inactive rows keep their settled states."""

import torch
from torch.nn import functional as F

from ..inference import Inference, _gradients
from ..numpy import rows
from .operations import product


def squared_error(error):
    return error.flatten(1).square().sum(1) * 0.5


def readout(loss, prediction, target, latent):
    scores = prediction
    if latent is not None:
        scores = latent.solve(rows(prediction).T, transpose=True).T.reshape_as(prediction)
    if loss.name in ("cross_entropy", "kl_divergence"):
        logs = scores.log_softmax(-1)
        terms = -target * logs
        if loss.name == "kl_divergence":
            terms = terms + torch.special.xlogy(target, target)
        drive = target - target.sum(-1, keepdim=True) * logs.exp()
    elif loss.name == "binary_cross_entropy":
        terms = F.binary_cross_entropy_with_logits(scores, target, reduction="none")
        drive = target - scores.sigmoid()
    elif loss.name == "mae":
        diff = target - scores
        terms, drive = diff.abs(), diff.sign()
    else:
        diff = target - scores
        drive = diff.clamp(-loss.delta, loss.delta)
        terms = drive * (diff - 0.5 * drive)
    if latent is not None:
        drive = latent.solve(rows(drive).T).T.reshape_as(scores)
    return terms.flatten(1).sum(1), drive, scores


def signals(plan, layers, states, cache):
    errors, deltas = [], []
    energy = states[0].new_zeros(len(states[0]))
    for i, layer in enumerate(layers):
        if i in cache:
            raw, h = cache[i]
        else:
            raw = layer.raw(*plan.arguments(states, i))
            h = layer.activate(raw)
        z = states[plan.inputs + i]
        error = layer.transform(z) - h
        if layer.loss is None:
            drive = error
            energy += squared_error(error)
        else:
            value, drive, _ = readout(layer.loss, h, z, layer.latent)
            energy += value
        errors.append(error)
        deltas.append(product(layer.activation, raw, h, drive))
    return tuple(errors), tuple(deltas), energy


def select(mask, a, b):
    return torch.where(mask.view(-1, *([1] * (a.ndim - 1))), a, b)


@torch.no_grad()
def relax(plan, layers, fixed, cfg, generator, options, *, recording=False):
    x = fixed[0]
    clamped = len(fixed) > plan.inputs
    free = tuple(j for j in range(plan.inputs, len(plan.names)) if j not in fixed)
    init = cfg.init if cfg.init != "auto" else ("random" if clamped else "forward")
    states = [fixed[i] for i in range(plan.inputs)]
    cache = {}
    for i, layer in enumerate(layers):
        j = plan.inputs + i
        if all(k in fixed for k in plan.parents[i]):
            raw = layer.raw(*plan.arguments(states, i))
            cache[i] = (raw, layer.activate(raw))
        if j in fixed:
            z = fixed[j]
        elif init == "forward":
            z = cache[i][1] if i in cache else layer.forward(*plan.arguments(states, i))
        elif init == "zeros":
            z = x.new_zeros((len(x), *layer.shape))
        else:
            z = (
                torch.randn((len(x), *layer.shape), generator=generator, **options)
                * cfg.noise_std
            )
        states.append(z)

    errors, deltas, energy = signals(plan, layers, states, cache)
    initial = previous = energy
    steps = torch.zeros(len(x), device=x.device, dtype=torch.long)
    quiet = torch.zeros_like(steps)
    active = torch.ones_like(steps, dtype=torch.bool)
    coupled = any(layer.operation.couples_examples for layer in layers)
    velocity = [torch.zeros_like(states[i]) for i in free]
    history = [energy.mean()]
    for t in range(cfg.steps if free else 0):
        if cfg.adaptive_t and t % cfg.check_every == 0:
            done = energy <= initial * cfg.tolerance + 1e-12
            if clamped and t:
                stable = (previous - energy).abs() <= cfg.tolerance * previous + 1e-12
                quiet = torch.where(stable, quiet + 1, 0)
                done = done | (quiet >= cfg.patience)
                previous = energy
            if t >= cfg.min_steps:
                active = active & ~(done.all() if coupled else done)
                if not recording and not active.any():
                    break
        steps += active
        gradients = _gradients(plan, layers, states, errors, deltas, free)
        moves = [
            v.mul(cfg.momentum).add_(g, alpha=-cfg.step_size)
            for v, g in zip(velocity, gradients, strict=True)
        ]
        for attempt in range(33):
            trial = states.copy()
            for j, move in zip(free, moves, strict=True):
                trial[j] = (
                    select(active, states[j] + move, states[j])
                    if cfg.adaptive_t
                    else states[j] + move
                )
            new_errors, new_deltas, proposed = signals(plan, layers, trial, cache)
            if clamped:
                break
            bad = (proposed > energy) | ~torch.isfinite(proposed)
            if not bad.any():
                break
            moves = [
                select(bad, g * (-cfg.step_size / 2**attempt), v)
                for g, v in zip(gradients, moves, strict=True)
            ]
        else:
            raise FloatingPointError("Free relaxation failed to descend. Reduce step_size.")
        states, velocity = trial, moves
        errors, deltas, energy = new_errors, new_deltas, proposed
        history.append(energy.mean())
    history = torch.stack(history)
    if not recording and not torch.isfinite(history).all():
        raise FloatingPointError("Nonfinite inference energy. Reduce step_size.")
    return Inference(tuple(states), errors, deltas, history, steps, plan, energy)
