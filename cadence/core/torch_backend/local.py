"""Predictive states and single-operation rules. All messages stop at the next state."""

from weakref import ref

import torch
from torch import nn
from torch.nn import functional as F

from ...operations.torch_activations import activation, relu_change
from ...operations.torch_normalization import RMSNorm


def rows(x):
    return x.reshape(-1, x.size(-1))


class State:
    """A node stores the reference prediction and its own scaled displacement."""

    def __init__(self, parents, reference, gain=None):
        self.parents = tuple(parents)
        # The graph owns the states. A strong reference in both directions
        # would keep an entire batch of GPU tensors alive until cyclic GC.
        self._children = []
        for port, parent in enumerate(self.parents):
            parent._children.append((ref(self), port))
        self.gain = gain
        self.ref = reference
        self.initial = reference if gain is None else reference / gain
        self.value = self.initial
        self.q = torch.zeros_like(reference)
        self.change = 0.0
        self.error = self.q
        self.messages = [0.0] * len(parents)

    @property
    def children(self):
        return [(child(), port) for child, port in self._children]

    def cost(self, port):
        return self.ref.new_tensor(1.0)

    def learn(self):
        return ()

    def commit(self, q):
        self.q = q
        self.value = self.initial + self.scale * self.displacement()

    def displacement(self):
        return self.q if self.gain is None else self.q / self.gain


class Input(State):
    """A clamped input. It never enters the relaxation schedule."""


class EmbeddingState(State):
    def __init__(self, ids, token, position, gain=None):
        self.ids, self.token, self.position = ids, token.weight, position
        super().__init__((), token(ids) + position[: ids.size(1)], gain)

    def learn(self):
        table = torch.zeros_like(self.token)
        table.index_add_(0, self.ids.flatten(), rows(self.error))
        pos = torch.zeros_like(self.position)
        pos[: self.ids.size(1)] = self.error.sum(0)
        return ((self.token, table), (self.position, pos))


def slope(name, x):
    """Differentiate one pointwise activation at an isolated, fixed input.

    No affine map, parameter, state, task error, or earlier relaxation round
    belongs to this graph. Ones give the diagonal of the pointwise Jacobian.
    """
    if name == "linear":
        return 1.0
    if name == "relu":
        return x > 0
    if name not in ("gelu", "tanh", "sigmoid", "silu", "swish"):
        raise ValueError(f"No local activation rule for {name!r}")
    with torch.inference_mode(False), torch.enable_grad():
        # Clone inside this scope, even if the caller supplied an inference tensor.
        point = x.detach().clone().requires_grad_(True)
        prediction = activation(name, point)
        (derivative,) = torch.autograd.grad(prediction, point, torch.ones_like(prediction))
    return derivative.detach()


def gate_change(name, raw, d, scale):
    """Scaled activation difference and local slope at the current state."""
    if name == "linear":
        return d, 1.0
    safe = scale.clamp_min(torch.finfo(d.dtype).tiny)
    if name == "relu":
        return relu_change(raw / safe, d)
    shift = scale * d
    current = raw + shift
    # For small shifts a midpoint expansion avoids subtracting nearly equal
    # predictions. Its relative truncation error is quadratic in the shift.
    midpoint = d * slope(name, raw + 0.5 * shift)
    difference = (activation(name, current) - activation(name, raw)) / safe
    small = shift.abs() <= torch.finfo(d.dtype).eps ** (1 / 3)
    return torch.where(small, midpoint, difference), slope(name, current)


class LinearState(State):
    """One affine predictor and its pointwise gate, with a fixed dropout mask."""

    def __init__(self, parent, layer, name="linear", gain=None, dropout=None):
        self.layer, self.name = layer, name
        self.raw = layer(parent.initial)
        self.gate = slope(name, self.raw)
        self.mask = 1.0
        if dropout is not None and dropout.training and dropout.p:
            self.mask = dropout(torch.ones_like(self.raw))
        super().__init__((parent,), activation(name, self.raw) * self.mask, gain)

    def cost(self, port):
        weight = self.layer.weight
        v = self.parents[0].gain
        return (weight if v is None else weight / v).square().sum()

    def refresh(self, dx):
        d = F.linear(dx, self.layer.weight)
        change, self.gate = gate_change(self.name, self.raw, d, self.scale)
        self.change = change * self.mask

    def feedback(self):
        self.delta = self.error * self.gate * self.mask
        if not isinstance(self.parents[0], Input):
            self.messages = (self.delta @ self.layer.weight,)

    def learn(self):
        delta = rows(self.delta)
        yield self.layer.weight, delta.T @ rows(self.parents[0].value)
        if self.layer.bias is not None:
            yield self.layer.bias, delta.sum(0)


class GateState(State):
    def __init__(self, parent, name):
        self.name = name
        super().__init__((parent,), activation(name, parent.initial))

    def refresh(self, dx):
        self.change, _ = gate_change(self.name, self.parents[0].initial, dx, self.scale)

    def feedback(self):
        self.messages = (self.error * slope(self.name, self.parents[0].value),)


class NormState(State):
    """One normalization with its own local error and scale/bias update."""

    def __init__(self, parent, layer, gain=None):
        self.layer = layer
        self.center = isinstance(layer, nn.LayerNorm)
        if not self.center and not isinstance(layer, RMSNorm):
            raise TypeError("Expected LayerNorm or RMSNorm")
        x = parent.initial
        self.eps = layer.eps if self.center else torch.finfo(x.dtype).eps
        self.base = self.centered(x)
        self.inv0 = self.inv = self.inverse(self.base)
        self.h = self.base * self.inv
        super().__init__((parent,), layer(x), gain)

    def centered(self, x):
        return x - x.mean(-1, keepdim=True) if self.center else x

    def inverse(self, x):
        return (x.square().mean(-1, keepdim=True) + self.eps).rsqrt()

    def cost(self, port):
        return (self.layer.weight.abs().amax() * self.inv0.amax()).square()

    def refresh(self, dx):
        d = self.centered(dx)
        a = self.base + self.scale * d
        self.inv = self.inverse(a)
        self.h = a * self.inv
        # Rationalized inverse-standard-deviation difference, divided by scale.
        dv = ((self.base + a) * d).mean(-1, keepdim=True)
        change = -dv * (self.inv0 * self.inv).square() / (self.inv0 + self.inv)
        self.change = self.layer.weight * (d * self.inv + self.base * change)

    def feedback(self):
        a = self.error * self.layer.weight
        self.messages = (self.inv * (self.centered(a) - self.h * (a * self.h).mean(-1, True)),)

    def learn(self):
        yield self.layer.weight, rows(self.h * self.error).sum(0)
        if self.center and self.layer.bias is not None:
            yield self.layer.bias, rows(self.error).sum(0)


class SumState(State):
    def __init__(self, left, right, gain=None):
        super().__init__((left, right), left.initial + right.initial, gain)

    def refresh(self, left, right):
        self.change = left + right

    def feedback(self):
        self.messages = (self.error, self.error)


class ConcatState(State):
    def __init__(self, *parts):
        super().__init__(parts, torch.cat([p.initial for p in parts], dim=-1))

    def refresh(self, *ds):
        self.change = torch.cat(ds, dim=-1)

    def feedback(self):
        self.messages = self.error.split([p.ref.size(-1) for p in self.parents], -1)


class AttentionLayout:
    """Coordinate changes only. Rotary transforms use their inverse on messages."""

    def __init__(self, heads, rotary=None, reference=False):
        self.heads, self.rotary, self.reference = heads, rotary, reference

    def split(self, x, rotate=False):
        b, t, d = x.shape
        if rotate and self.rotary is not None:
            x = self.rotary(x)
        if self.reference:
            return x.reshape(b, self.heads, t, d // self.heads)
        return x.reshape(b, t, self.heads, d // self.heads).transpose(1, 2)

    def join(self, x, rotate=False):
        b, h, t, k = x.shape
        value = (x if self.reference else x.transpose(1, 2)).reshape(b, t, h * k)
        if rotate and self.rotary is not None:
            value = self.rotary(value, inverse=True)
        return value


class ProbabilityState(State):
    """Scaled query-key products with a causal softmax activation."""

    def __init__(self, qkv, layout):
        self.layout = layout
        self.q0, self.k0 = self.query, self.key = self.parts(qkv.initial)
        self.factor = self.query.size(-1) ** -0.5
        scores = (self.query @ self.key.transpose(-1, -2)) * self.factor
        mask = scores.new_ones(scores.shape[-2:], dtype=torch.bool).triu(1)
        self.probs = scores.masked_fill(mask, -torch.inf).softmax(-1)
        super().__init__((qkv,), self.probs)

    def parts(self, value):
        q, k, _ = value.chunk(3, -1)
        return self.layout.split(q, True), self.layout.split(k, True)

    def cost(self, port):
        q, k = self.q0, self.k0
        return (q.square().sum((-1, -2)) + k.square().sum((-1, -2))).amax() * self.factor**2

    def refresh(self, dx):
        dq, dk = self.parts(dx)
        self.query, self.key = self.parts(self.parents[0].value)
        dr = (dq @ self.key.transpose(-1, -2) + self.q0 @ dk.transpose(-1, -2)) * self.factor
        # Reweight the reference probabilities using expm1 for tiny logit changes.
        s = self.scale.clamp_min(torch.finfo(dr.dtype).tiny)
        shift = dr * self.scale
        u = torch.where(shift.abs() < torch.finfo(dr.dtype).eps, dr, shift.expm1() / s)
        avg = (self.ref * u).sum(-1, True)
        self.change = self.ref * (u - avg) / (1 + s * avg)
        self.probs = self.ref + self.scale * self.change

    def feedback(self):
        p = self.probs
        d = p * (self.error - (self.error * p).sum(-1, True)) * self.factor
        q = self.layout.join(d @ self.key, True)
        k = self.layout.join(d.transpose(-1, -2) @ self.query, True)
        self.messages = (torch.cat((q, k, torch.zeros_like(k)), -1),)


class MixState(State):
    """Weighted values. Probability errors and value errors arrive next round."""

    def __init__(self, probs, qkv, layout, gain=None):
        self.layout = layout
        self.v0 = self.values(qkv.initial)
        super().__init__((probs, qkv), self.merge(probs.initial @ self.v0), gain)

    def values(self, x):
        return self.layout.split(x.chunk(3, -1)[2])

    @staticmethod
    def merge(x):
        return x.transpose(1, 2).flatten(2)

    def cost(self, port):
        matrix = self.v0 if port == 0 else self.parents[0].initial
        return matrix.square().sum((-1, -2)).amax()

    def refresh(self, dp, dx):
        self.change = self.merge(
            dp @ self.values(self.parents[1].value) + self.parents[0].initial @ self.values(dx)
        )

    def feedback(self):
        p, qkv = self.parents
        b, t, d = self.error.shape
        h = self.layout.heads
        e = self.error.view(b, t, h, d // h).transpose(1, 2)
        dv = self.layout.join(p.value.transpose(-1, -2) @ e)
        # Future attention weights are clamped throughout inference as well
        # as in the initial causal prediction.
        self.messages = (
            (e @ self.values(qkv.value).transpose(-1, -2)).tril(),
            F.pad(dv, (2 * d, 0)),
        )
