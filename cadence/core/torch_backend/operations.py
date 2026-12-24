"""PyTorch predictions. Autograd is local to one operation, never across relaxation."""

from dataclasses import replace

import torch
from torch.nn import functional as F

from ...layers.attention import SelfAttention
from ...layers.base import BoundLayer
from ...layers.convolution import Convolution, SeparableConv2D, spatial_tuple
from ...layers.dense import Dense
from ...layers.dropout import Dropout
from ...layers.pooling import AdaptiveMaxPool2D, MaxPool2D
from ...layers.regularization import SpectralNorm, WeightNorm
from ...layers.spiking import LIF
from ...layers.upsampling import Upsample2D
from ...operations.activations import GLU, Activation, PReLU
from ...operations.embedding import Embedding, PositionalEncoding
from ...operations.normalization import BatchNorm, GroupNorm, InstanceNorm, LayerNorm, RMSNorm
from ...operations.tensor import (
    Add,
    Concat,
    Flatten,
    Mean,
    Multiply,
    Permute,
    Reshape,
    Select,
    Stack,
)
from ..numpy import rows
from ..torch import TorchOperation
from .latent import Latent


def activation(name, x):
    if name == "linear":
        return x
    if name in ("softmax", "log_softmax"):
        return getattr(F, name)(x, dim=-1)
    name = {"hard_sigmoid": "hardsigmoid", "hard_swish": "hardswish", "swish": "silu"}.get(
        name, name
    )
    return getattr(F, name)(x)


def product(name, raw, h, v, transpose=True):
    if name == "linear":
        return v
    if name == "relu":
        return v * (h > 0)
    if name == "tanh":
        return v * (1 - h.square())
    if name == "sigmoid":
        return v * h * (1 - h)
    if name == "log_softmax" and not transpose:
        return v - (v * h.exp()).sum(-1, keepdim=True)
    with torch.enable_grad():
        x = raw.detach().requires_grad_()
        return torch.autograd.grad(activation(name, x), x, v)[0]


def spatial_padding(shape, out, kernel, stride, dilation, starts):
    pads = []
    for n, m, k, s, d, p in zip(shape, out, kernel, stride, dilation, starts, strict=True):
        pads[:0] = [p, max(0, (m - 1) * s + (k - 1) * d + 1 - n - p)]
    return pads


def conv(op, x, p):
    if isinstance(op, SeparableConv2D):
        depth = conv(op._depthwise(x.shape[-1]), x, {"W": p["kernel"]})
        return F.linear(depth, p["W"].T, p.get("b"))
    out, starts = op._geometry(x.shape[1:])
    w = p["W"].movedim((-1, -2), (0, 1))
    value = x.movedim(-1, 1)
    if op.transpose:
        # Store all kernels as (*kernel, in/group, out), including transposed ones.
        w = w.unflatten(0, (op.groups, -1)).transpose(1, 2).flatten(0, 1)
        fn = getattr(F, f"conv_transpose{op.dimensions}d")
        result = fn(value, w, stride=op.stride, dilation=op.dilation, groups=op.groups)
        pads = []
        for n, m, start in zip(result.shape[2:], out, starts, strict=True):
            pads[:0] = [-start, m + start - n]
        result = F.pad(result, pads).movedim(1, -1)
        return result + p.get("b", 0)
    pads = spatial_padding(x.shape[1:-1], out, op.kernel_size, op.stride, op.dilation, starts)
    fn = getattr(F, f"conv{op.dimensions}d")
    result = fn(
        F.pad(value, pads),
        w,
        p.get("b"),
        stride=op.stride,
        dilation=op.dilation,
        groups=op.groups,
    )
    return result.movedim(1, -1)


def pool(op, x):
    a = x.movedim(-1, 1)
    kind = "avg" if op.average else "max"
    if isinstance(op, AdaptiveMaxPool2D):
        fn = getattr(F, f"adaptive_{kind}_pool{op.dimensions}d")
        result = fn(a, op.output_size)
        return result.flatten(1) if op.squeeze else result.movedim(1, -1)
    size = spatial_tuple(op.size, op.dimensions, "size")
    stride = size if op.stride is None else spatial_tuple(op.stride, op.dimensions, "stride")
    out = op.output_shape(x.shape[1:])[:-1]
    if op.padding == "same":
        starts = tuple(
            max(0, (m - 1) * s + k - n) // 2
            for m, s, k, n in zip(out, stride, size, x.shape[1:-1], strict=True)
        )
    else:
        starts = (
            (0,) * op.dimensions
            if op.padding == "valid"
            else spatial_tuple(op.padding, op.dimensions, "padding", 0)
        )
    pads = spatial_padding(x.shape[1:-1], out, size, stride, (1,) * op.dimensions, starts)
    fn = getattr(F, f"{kind}_pool{op.dimensions}d")
    result = fn(F.pad(a, pads, value=0 if op.average else -torch.inf), size, stride)
    if op.average and any(pads):
        valid = fn(F.pad(torch.ones_like(a[:1, :1]), pads), size, stride)
        result = result / valid
    return result.movedim(1, -1)


def normalize(op, x, p):
    if isinstance(op, BatchNorm) and not op._training:
        mean = 0.0 if op.running_mean is None else op.running_mean
        var = x.new_ones(()) if op.running_var is None else op.running_var
        h = (x - mean) * torch.rsqrt(var + op.epsilon)
    elif isinstance(op, RMSNorm):
        h = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + op.epsilon)
    else:
        a = x
        axes = (-1,)
        if isinstance(op, BatchNorm):
            axes = tuple(range(x.ndim - 1))
        elif isinstance(op, GroupNorm):
            a = x.unflatten(-1, (op.groups, -1))
            axes = (*range(1, x.ndim - 1), -1)
        elif isinstance(op, InstanceNorm):
            axes = tuple(range(1, x.ndim - 1))
        centered = a - a.mean(axes, keepdim=True)
        h = (
            centered * torch.rsqrt(centered.square().mean(axes, keepdim=True) + op.epsilon)
        ).reshape_as(x)
    return h * p["scale"] + p.get("offset", 0.0)


def compute(op, inputs, p):
    x = inputs[0]
    if type(op) is Dense:
        return F.linear(x, p["W"].T, p.get("b"))
    if isinstance(op, TorchOperation):
        return op.compute(inputs, p)
    if isinstance(op, Convolution):
        return conv(op, x, p)
    if isinstance(op, (MaxPool2D, AdaptiveMaxPool2D)):
        return pool(op, x)
    if isinstance(op, WeightNorm):
        w = p["W"]
        if isinstance(op, SpectralNorm):
            w = w / torch.linalg.matrix_norm(rows(w), 2).clamp_min(1e-12)
        else:
            w = w * p["gain"] / (rows(w).square().sum(0) + 1e-12).sqrt()
        return compute(op.layer, inputs, dict(p, W=w))
    if isinstance(op, LayerNorm):
        return normalize(op, x, p)
    if isinstance(op, Dropout):
        return x if op._mask is None else x * op._mask
    if isinstance(op, Activation):
        return activation(op.name, x)
    if isinstance(op, PReLU):
        return torch.where(x >= 0, x, x * p["alpha"])
    if isinstance(op, GLU):
        a, b = x.chunk(2, -1)
        return a * activation(op.gate, b)
    if isinstance(op, Embedding):
        if not ((x == x.floor()) & (x >= 0) & (x < op.vocab_size)).all():
            raise ValueError("Invalid token IDs")
        return F.embedding(x.long(), p["table"])
    if isinstance(op, PositionalEncoding):
        if op.learned:
            return x + p["positions"]
        t, d = x.shape[1:]
        freq = torch.arange(0, d, 2, device=x.device, dtype=x.dtype)
        angles = torch.arange(t, device=x.device, dtype=x.dtype)[:, None] / (
            10000 ** (freq / d)
        )
        return x + torch.stack((angles.sin(), angles.cos()), -1).flatten(1)[:, :d]
    if isinstance(op, Add):
        return sum(inputs)
    if isinstance(op, Multiply):
        return x * inputs[1]
    if isinstance(op, Concat):
        return torch.cat(inputs, dim=1 + op.axis % (x.ndim - 1))
    if isinstance(op, Stack):
        return torch.stack(inputs, dim=1 + op.axis % x.ndim)
    if isinstance(op, Mean):
        return x.mean(1 + op.axis % (x.ndim - 1), keepdim=op.keepdims)
    if isinstance(op, Flatten):
        return x.flatten(1)
    if isinstance(op, Reshape):
        return x.reshape(len(x), *op.shape)
    if isinstance(op, Permute):
        return x.permute(0, *(i + 1 for i in op.axes))
    if isinstance(op, Select):
        return x[:, op.index]
    if isinstance(op, Upsample2D):
        for i, s in enumerate(spatial_tuple(op.scale, op.dimensions, "scale"), 1):
            x = x.repeat_interleave(s, dim=i)
        return x
    if isinstance(op, LIF):
        v = torch.zeros_like(x[:, 0])
        out = []
        for current in x.unbind(1):
            v = op.decay * v + current
            excess = v - op.threshold
            smooth = (op.slope * excess).sigmoid()
            spike = (excess >= 0).to(x.dtype) + (smooth - smooth.detach())
            v = v - op.threshold * spike
            out.append(spike)
        return torch.stack(out, 1)
    raise TypeError(f"{type(op).__name__} needs a TorchOperation.compute implementation")


class TorchLayer(BoundLayer):
    @torch.no_grad()
    def install(self, candidate):
        # A paired update can replace V. Keep the original tensor registered
        # with an external optimizer, including through manual consolidation.
        latent = self.latent
        super().install(candidate)
        if latent is not None and latent.rank is None and latent is not self.latent:
            latent.parameters[0].copy_(self.latent.parameters[0])
            self.latent = latent

    def __init__(self, source, backend):
        self.__dict__.update(vars(source))
        self.params = {k: backend.tensor(v) for k, v in source.params.items()}
        self.latent = Latent.bind(self, backend.tensor)
        if isinstance(self.operation, BatchNorm):
            stats = {
                name: backend.tensor(value)
                for name in ("running_mean", "running_var")
                if (value := getattr(self.operation, name)) is not None
            }
            self.operation = replace(self.operation, **stats)
        if isinstance(self.operation, TorchOperation):
            self.operation = replace(self.operation, device=str(backend.device))

    @property
    def V(self):
        return self.latent.matrix() if self.latent else None

    @property
    def rank(self):
        return self.latent.rank if self.latent else None

    @property
    def parameter_count(self):
        n = sum(p.numel() for p in self.params.values())
        if not self.latent:
            return n
        if self.spec.structure == "block":
            d, k = self.spec.units, self.spec.block_size
            return n + (d // k) * k * k + (d % k) ** 2
        return n + sum(p.numel() for p in self.latent.parameters)

    def training_operation(self, size, generator, options):
        op = self.operation
        if isinstance(op, BatchNorm):
            return replace(op, _training=True)
        if isinstance(op, Dropout) and op.rate:
            shape, rate = (size, *op.mask_shape(self.shape)), op.rate
        elif isinstance(op, SelfAttention) and op.dropout:
            shape = (size, op.heads, self.shape[0], op._key_length(self.shape))
            rate = op.dropout
        else:
            return op
        mask = torch.rand(shape, generator=generator, **options) >= rate
        return replace(op, _mask=mask.to(options["dtype"]) / (1 - rate))

    def after_batch(self, inputs):
        op = self.operation
        if isinstance(op, BatchNorm):
            x = rows(inputs[0])
            m = op.momentum
            mean = op.running_mean if op.running_mean is not None else 0.0
            var = op.running_var if op.running_var is not None else 1.0
            return replace(
                op,
                running_mean=(1 - m) * mean + m * x.mean(0),
                running_var=(1 - m) * var + m * x.var(0, unbiased=False),
            )
        return op

    def activate(self, raw):
        return activation(self.activation, raw)

    def raw(self, *inputs, params=None):
        value = compute(self.operation, inputs, self.params if params is None else params)
        if value.shape != (len(inputs[0]), *self.shape):
            raise ValueError(f"Unexpected output shape {value.shape} for {self.operation}")
        return value

    def transform(self, x, *, transpose=False):
        return x if self.latent is None else self.latent.apply(x, transpose)

    def feedback(self, inputs, delta):
        if type(self.operation) is Dense:
            return (delta @ self.W.T,)
        with torch.enable_grad():
            xs = tuple(x.detach().requires_grad_() for x in inputs)
            return torch.autograd.grad(self.raw(*xs), xs, delta)

    def parameter_gradients(self, inputs, delta):
        if not self.params:
            return {}
        if type(self.operation) is Dense:
            grads = {"W": rows(inputs[0]).T @ rows(delta)}
            if self.b is not None:
                grads["b"] = rows(delta).sum(0)
            return grads
        with torch.enable_grad():
            params = {k: p.detach().requires_grad_() for k, p in self.params.items()}
            grads = torch.autograd.grad(
                self.raw(*inputs, params=params), tuple(params.values()), delta
            )
            return dict(zip(params, grads, strict=True))

    def parameter_response(self, inputs, step):
        if type(self.operation) is Dense:
            return self.raw(*inputs, params=step)

        def predict(*values):
            return self.raw(*inputs, params=dict(zip(self.params, values, strict=True)))

        return torch.autograd.functional.jvp(
            predict, tuple(self.params.values()), tuple(step[k] for k in self.params)
        )[1]
