"""Synchronous scaled-state relaxation for chains of predictors with linear classification heads."""

import torch
from torch.nn import functional as F

from ...operations.torch_activations import relu_change


def classification_signal(logits, labels):
    """Negative gradient of summed cross-entropy for integer labels."""
    signal = -logits.softmax(-1)
    index = labels.unsqueeze(-1)
    return signal.scatter_add_(-1, index, torch.ones_like(index, dtype=logits.dtype))


@torch.no_grad()
def relu_head_directions(
    x, y, *, encoder, encoder_params, hidden, readout, gains, cap=30, tolerance=1e-3
):
    """Relax an arbitrary encoder followed by a ReLU projection and linear readout."""
    v1, v2 = gains
    with torch.enable_grad():
        prediction = encoder(x).flatten(0, -2)
    h1 = prediction.detach()
    target = y.reshape(-1)
    n = target.numel()
    u2 = hidden.weight / v1
    u3 = readout.weight / v2
    beta = 0.2**2 / u2.square().sum().clamp_min(1e-12)
    s2 = 0.2**2 / u3.square().sum().clamp_min(1e-12)
    s1 = beta * s2
    r2 = F.linear(h1, u2, hidden.bias)
    h2 = r2.relu()
    a = r2 / s2
    q1, q2 = torch.zeros_like(h1), torch.zeros_like(h2)
    changed1 = changed2 = True
    # Re-evaluate affected signals after each simultaneous commit, including at cap.
    for rounds in range(cap + 1):
        if changed1:
            u = beta * F.linear(q1, u2)
            c, gate = relu_change(a, u)
        if changed2:
            logits = F.linear(h2 + s2 * q2, u3, readout.bias)
            delta3 = classification_signal(logits, target)
            feedback = delta3 @ u3
        eps2 = q2 - c
        delta2 = eps2 * gate
        next1, next2 = delta2 @ u2, c + feedback
        residual = torch.stack(
            [
                (new - old).norm() / old.norm().clamp_min(1e-10)
                for new, old in ((next1, q1), (next2, q2))
            ]
        )
        changed1, changed2 = (residual > tolerance).tolist()
        if not (changed1 or changed2) or rounds == cap:
            break
        if changed1:
            q1 = next1
        if changed2:
            q2 = next2

    z1 = (h1 + s1 * q1) / v1
    z2 = (h2 + s2 * q2) / v2
    # Only the first predictor's local vector-Jacobian product uses autograd.
    directions = (
        torch.autograd.grad(prediction, encoder_params, q1 / n),
        (delta2.T @ z1 / n, delta2.mean(0)),
        (delta3.T @ z2 / n, delta3.mean(0)),
    )
    gain_grads = ((v1, (z1 * q1).mean(0)), (v2, (z2 * eps2).mean(0)))
    return directions, gain_grads, rounds, residual.max()


@torch.no_grad()
def precision_ratios(weights, gains, *, coupling=0.05, readout_coupling=0.2):
    """Frobenius proxies for nonlinear edges with a linear readout."""
    sizes = torch.stack(
        [
            sum((layer.weight / v).square().sum() for layer in consumers)
            for consumers, v in zip(weights, gains, strict=True)
        ]
    )
    # Leave extra margin on nonlinear edges for normalization and attention.
    budgets = sizes.new_full(sizes.shape, coupling)
    budgets[-1] = readout_coupling
    return budgets.square() / sizes.clamp_min(1.0)


@torch.no_grad()
def chain_directions(x, y, *, predictors, gains, readout, groups, beta, cap=30, tolerance=1e-3):
    """Relax a chain with one feature gain and inverse precision ratio per stage.

    Predictors operate on (..., features) tensors. Each input is detached from its
    parent. Group each parameter once, even when several predictors use it.
    """
    n = len(gains)
    if not n or len(predictors) != n or len(beta) != n:
        raise ValueError("Each predictor needs a gain and a precision ratio")
    # Keep the ratios explicitly even if a deep state's inverse precision underflows.
    scales = beta.flip(0).cumprod(0).flip(0)
    inputs, outputs, reference = [], [], []
    residual = gains[0].new_zeros(n)
    value = x
    for i, fn in enumerate(predictors):
        inputs.append(value)
        with torch.enable_grad():
            outputs.append(fn(value))
        reference.append(outputs[-1].detach())
        value = (reference[-1] / gains[i]).requires_grad_()

    q = [torch.zeros_like(h) for h in reference]
    change = list(q)
    errors = list(q)
    feedback = list(q)
    changed = set()
    dirty = {n - 1}
    for rounds in range(cap + 1):
        # A new parent changes its child's prediction and local Jacobian.
        for i in changed:
            if i + 1 == n:
                continue
            j = i + 1
            base = reference[i] / gains[i]
            direction = q[i] / gains[i]
            displacement = scales[i] * direction
            # Midpoint directional derivative approximates the scaled prediction
            # change without subtracting two nearly equal floating point values.
            _, tangent = torch.func.jvp(
                predictors[j], (base + 0.5 * displacement,), (direction,)
            )
            change[j] = beta[i] * tangent
            inputs[j] = (base + displacement).requires_grad_()
            with torch.enable_grad():
                outputs[j] = predictors[j](inputs[j])
            dirty.add(j)

        last = n - 1
        if rounds == 0 or last in changed:
            z = (reference[last] + scales[last] * q[last]) / gains[last]
            with torch.enable_grad():
                logits = readout(z)
            task = classification_signal(logits, y)
            feedback[last] = (task @ readout.weight) / gains[last]

        pending = set(dirty)
        for i in dirty:
            errors[i] = q[i] - change[i]
            if i:
                (product,) = torch.autograd.grad(
                    outputs[i], inputs[i], errors[i], retain_graph=True
                )
                feedback[i - 1] = product / gains[i - 1]
                pending.add(i - 1)

        proposals = {i: change[i] + feedback[i] for i in pending}
        for i, new in proposals.items():
            residual[i] = (new - q[i]).norm() / q[i].norm().clamp_min(1e-10)
        changed = {i for i, active in enumerate((residual > tolerance).tolist()) if active}
        if not changed or rounds == cap:
            break
        for i in changed:
            q[i] = proposals[i]
        dirty = changed.copy()

    # Accumulate shared parameter contributions across detached local graphs.
    groups = tuple(tuple(group) for group in groups)
    params = [p for group in groups for p in group]
    grads = torch.autograd.grad(
        outputs + [logits], params, [e / y.numel() for e in (*errors, task)]
    )
    by_parameter = dict(zip(params, grads, strict=True))
    directions = [tuple(by_parameter[p] for p in group) for group in groups]
    gain_grads = [
        (v, (((reference[i] + scales[i] * q[i]) / v) * errors[i]).flatten(0, -2).mean(0))
        for i, v in enumerate(gains)
    ]
    return directions, gain_grads, rounds, residual.max()
