"""Predictive states and single-operation rules. All messages stop at the next state."""

from weakref import ref

import torch
from torch import nn
from torch.nn import functional as F

from ...operations.torch_activations import activation, relu_change
from ...operations.torch_normalization import RMSNorm
from .local_transform import LocalTransform


def rows(x):
    return x.reshape(-1, x.size(-1))


class State:
    """A node stores the reference prediction and its own scaled displacement."""

    def __init__(self, parents, reference, gain=None):
        self.parents = tuple(parents)
        # The graph owns the states. A strong reference in both directions
        # would keep an entire batch of GPU tensors alive until cyclic GC.
        self._children = []
        self.gain = gain
        self.ref = reference
        if isinstance(gain, LocalTransform):
            if reference.size(-1) != gain.spec.units:
                raise ValueError("V width must match the last state dimension")
            self._inverse_v = gain.inverse()
        else:
            self._inverse_v = None
        self.initial = self.coordinates(reference)
        self.value = self.initial
        self.q = torch.zeros_like(reference)
        self.change = 0.0
        self.error = self.q
        self.messages = [0.0] * len(parents)
        for port, parent in enumerate(self.parents):
            parent._children.append((ref(self), port))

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

    def coordinates(self, value, *, transpose=False):
        if self._inverse_v is not None:
            return self._inverse_v.apply(value, transpose=transpose)
        return value if self.gain is None else value / self.gain

    def displacement(self):
        return self.coordinates(self.q)

    def inverse_bound(self):
        if self._inverse_v is not None:
            # ||D||_2 <= ||D||_F <= radius < 1.
            return (1 - self.gain.spec.radius) ** -2
        return 1 if self.gain is None else self.gain.abs().amin().square().reciprocal()


class Input(State):
    """A clamped input. It never enters the relaxation schedule."""


class EmbeddingState(State):
    def __init__(self, ids, token, position, gain=None):
        self.ids, self.token, self.position = ids, token.weight, position
        value = token(ids)
        super().__init__(
            (), value if position is None else value + position[: ids.size(1)], gain
        )

    def learn(self):
        table = torch.zeros_like(self.token)
        table.index_add_(0, self.ids.flatten(), rows(self.error))
        if self.position is None:
            return ((self.token, table),)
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


def gate_bound(name):
    # Upper bounds on the absolute pointwise derivative. GELU and SiLU
    # can amplify a perturbation even without trainable weights.
    return {"gelu": 1.13, "silu": 1.10, "swish": 1.10, "sigmoid": 0.25}.get(name, 1.0)


class AffineState(State):
    """One affine predictor and its pointwise gate, with a fixed dropout mask."""

    def __init__(self, parent, layer, name="linear", gain=None, dropout=None):
        self.layer, self.name = layer, name
        self.raw = self.predict(parent.initial)
        self.gate = slope(name, self.raw)
        self.mask = 1.0
        self.amplification = gate_bound(name)
        if dropout is not None and dropout.training and dropout.p:
            self.mask = dropout(torch.ones_like(self.raw))
            self.amplification *= 0.0 if dropout.p == 1 else 1.0 / (1 - dropout.p)
        super().__init__((parent,), activation(name, self.raw) * self.mask, gain)

    def refresh(self, dx):
        change, self.gate = gate_change(self.name, self.raw, self.push(dx), self.scale)
        self.change = change * self.mask

    def feedback(self):
        self.delta = self.error * self.gate * self.mask
        if not isinstance(self.parents[0], Input):
            self.messages = (self.pull(self.delta),)

    def learn(self):
        if not hasattr(self, "delta"):
            return
        yield self.layer.weight, self.correlation(self.parents[0].value, self.delta)
        if self.layer.bias is not None:
            yield self.layer.bias, rows(self.delta).sum(0)


class LinearState(AffineState):
    def predict(self, x):
        return self.layer(x)

    def cost(self, port):
        weight = self.parents[0].coordinates(self.layer.weight, transpose=True)
        return weight.square().sum() * self.amplification**2

    def push(self, dx):
        return F.linear(dx, self.layer.weight)

    def pull(self, delta):
        return delta @ self.layer.weight

    def correlation(self, value, delta):
        return rows(delta).T @ rows(value)


class Conv2dState(AffineState):
    """NHWC state with a local NCHW PyTorch convolution and its two adjoints."""

    def predict(self, x):
        if (
            x.ndim != 4
            or self.layer.padding_mode != "zeros"
            or isinstance(self.layer.padding, str)
        ):
            raise ValueError("Expected NHWC inputs and numeric zero padding")
        c = self.layer
        self.options = dict(
            stride=c.stride, padding=c.padding, dilation=c.dilation, groups=c.groups
        )
        return c(x.movedim(-1, 1)).movedim(1, -1)

    def cost(self, port):
        # Each input pixel appears at most kh * kw times in the patch matrix.
        kh, kw = self.layer.kernel_size
        return self.layer.weight.square().sum() * (kh * kw * self.amplification**2)

    def push(self, dx):
        return F.conv2d(dx.movedim(-1, 1), self.layer.weight, **self.options).movedim(1, -1)

    def pull(self, delta):
        shape = self.parents[0].value.movedim(-1, 1).shape
        dx = nn.grad.conv2d_input(
            shape, self.layer.weight, delta.movedim(-1, 1), **self.options
        )
        return dx.movedim(1, -1)

    def correlation(self, value, delta):
        return nn.grad.conv2d_weight(
            value.movedim(-1, 1), self.layer.weight.shape, delta.movedim(-1, 1), **self.options
        )


class FlattenState(State):
    def __init__(self, parent, gain=None):
        super().__init__((parent,), parent.initial.flatten(1), gain)

    def refresh(self, dx):
        self.change = dx.flatten(1)

    def feedback(self):
        self.messages = (self.error.reshape_as(self.parents[0].value),)


class GateState(State):
    def __init__(self, parent, name):
        self.name = name
        super().__init__((parent,), activation(name, parent.initial))

    def cost(self, port):
        return self.ref.new_tensor(gate_bound(self.name) ** 2)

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
        self.logits = scores.masked_fill(mask, -torch.inf)
        self.probs = self.logits.softmax(-1)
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
        # Keep future keys clamped. A large shift can overflow expm1 or drive
        # the reweighting denominator to zero. Recompute those rows directly.
        dr = dr.tril()
        shift = dr * self.scale
        large = shift.abs().amax(-1, keepdim=True) > 0.5
        small = shift.masked_fill(large, 0)
        u = torch.where(small.abs() < torch.finfo(dr.dtype).eps, dr, small.expm1() / s)
        u = u.masked_fill(large, 0)
        avg = (self.ref * u).sum(-1, True)
        diff = self.ref * (u - avg) / (1 + s * avg)
        direct = (self.logits + shift).softmax(-1)
        self.change = torch.where(large, (direct - self.ref) / s, diff)
        self.probs = torch.where(large, direct, self.ref + self.scale * diff)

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
