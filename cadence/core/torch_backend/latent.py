"""On-device latent corrections and paired changes of coordinates."""

from dataclasses import dataclass, replace
from math import sqrt

import torch
from torch.nn import functional as F

from ...layers.dense import Dense
from ...mechanisms.consolidation import _assign, _matrix, interfaces
from ...mechanisms.consolidation import fold as fold_layers
from ..config import Layer, check_count
from ..numpy import rows


@dataclass(frozen=True)
class Latent:
    spec: Layer
    parameters: tuple
    mask: torch.Tensor | None = None

    @classmethod
    def bind(cls, layer, tensor):
        spec = layer.spec
        if layer.latent is None:
            return None
        if spec.rank is not None:
            return cls(spec, tuple(tensor(p) for p in layer.latent.parameters))
        x = next(iter(layer.params.values()), None)
        if x is None:
            x = tensor(0.0)
        zero = x.new_zeros
        if spec.structure == "diagonal":
            return cls(spec, (zero(spec.units),))
        mask = None
        if spec.structure == "block":
            ids = torch.arange(spec.units, device=x.device) // spec.block_size
            mask = ids[:, None] == ids[None, :]
        return cls(spec, (zero((spec.units, spec.units)),), mask)

    @property
    def diagonal(self):
        return self.spec.structure == "diagonal"

    @property
    def rank(self):
        return self.parameters[0].shape[1] if self.spec.rank is not None else None

    def correction(self):
        if self.rank is not None:
            u, v = self.parameters
            return u @ v.T
        return self.parameters[0]

    def matrix(self):
        d = self.correction()
        if self.diagonal:
            return torch.diag(1 + d)
        return torch.eye(len(d), device=d.device, dtype=d.dtype) + d

    def apply(self, x, transpose=False):
        if self.diagonal:
            return x * (1 + self.parameters[0])
        if self.rank is not None:
            u, v = self.parameters
            return x + ((x @ v) @ u.T if transpose else (x @ u) @ v.T)
        d = self.parameters[0]
        return x + x @ (d.T if transpose else d)

    def solve(self, rhs, transpose=False):
        if self.diagonal:
            return rhs / (1 + self.parameters[0][:, None])
        if self.rank is not None:
            if not self.rank:
                return rhs
            u, v = self.parameters
            if transpose:
                u, v = v, u
            eye = torch.eye(self.rank, device=u.device, dtype=u.dtype)
            return rhs - u @ torch.linalg.solve(eye + v.T @ u, v.T @ rhs)
        matrix = self.matrix()
        return torch.linalg.solve(matrix.T if transpose else matrix, rhs)

    def norm(self):
        return torch.linalg.vector_norm(self.correction())

    def scaled(self, fraction):
        if self.spec.rank == "auto" and isinstance(fraction, (float, int)) and fraction == 0:
            return replace(self, parameters=tuple(p[:, :0].clone() for p in self.parameters))
        *head, last = self.parameters
        return replace(self, parameters=(*head, last * fraction))

    def project(self):
        norm = self.norm()
        return self.scaled(
            (self.spec.radius / norm.clamp_min(torch.finfo(norm.dtype).tiny)).clamp_max(1)
        )

    @torch.no_grad()
    def project_in_place(self):
        # Keep the optimizer's tensor identities and moment estimates intact.
        if self.mask is not None:
            self.parameters[0].masked_fill_(~self.mask, 0)
        for p, projected in zip(self.parameters, self.project().parameters, strict=True):
            p.copy_(projected)

    def _truncate(self, proposal):
        u, s, vh = torch.linalg.svd(proposal, full_matrices=False)
        if s[0] <= torch.finfo(s.dtype).eps:
            return self.scaled(0)
        energy = (s / s[0]).square().cumsum(0)
        cap = max(1, int(len(s) * self.spec.rank_budget / 2))
        rank = min(cap, 1 + int(torch.searchsorted(energy, self.spec.rank_energy * energy[-1])))
        return replace(self, parameters=(u[:, :rank].contiguous(), vh[:rank].T * s[:rank]))

    def correction_gradient(self, z, error, n):
        """Derivative of mean local energy with respect to the correction V - I."""
        if self.diagonal:
            return (z * error).sum(0) / n
        g = z.T @ error / n
        return g if self.mask is None else g * self.mask

    def factor_gradients(self, z, error, n):
        u, v = self.parameters
        return z.T @ (error @ v) / n, error.T @ (z @ u) / n

    def direction(self, z, error, n, transform=None):
        # Compute the response of Z V to one local gradient step.
        if self.rank is not None and self.spec.rank != "auto":
            u, v = self.parameters
            gu, gv = self.factor_gradients(z, error, n)
            if transform:
                gu, gv = transform(self.parameters, (gu, gv))
            norm = (gu.square().sum() + gv.square().sum()).sqrt()
            response = (z @ gu) @ v.T + (z @ u) @ gv.T
            return (
                norm,
                response,
                lambda lr: replace(self, parameters=(u - lr * gu, v - lr * gv)),
            )
        g = self.correction_gradient(z, error, n)
        if transform:
            (g,) = transform((self.correction(),), (g,))
        response = z * g if self.diagonal else z @ g

        def trial(lr):
            updated = self.correction() - lr * g
            if self.spec.rank == "auto":
                return self._truncate(updated)
            return replace(self, parameters=(updated,))

        return torch.linalg.vector_norm(g), response, trial

    def pair(self, s, z, a, denominator, transpose):
        if self.diagonal:
            d = self.parameters[0]
            change = -s.square().sum(0) * d / denominator
            da = (-(s * z).sum(0) * d / denominator)[:, None] * a
            return da, lambda rate: replace(self, parameters=(d + rate * change,))
        if self.rank is not None:
            u, v = self.parameters
            if transpose:
                u, v = v, u
            da = -(s.T @ (z @ u)) @ (v.T @ a) / denominator
            du = -(s.T @ (s @ u)) / denominator

            def move(rate):
                updated = u + rate * du
                return replace(self, parameters=(v, updated) if transpose else (updated, v))

            return da, move
        d = self.parameters[0]
        q = d.T if transpose else d
        k = -(s.T @ (z @ q)) / denominator
        change = -(s.T @ (s @ q)) / denominator
        if self.mask is not None:
            k, change = k * self.mask, change * self.mask
        if transpose:
            change = change.T
        return k @ a, lambda rate: replace(self, parameters=(d + rate * change,))

    def expand(self, spec):
        extra = spec.units - self.spec.units
        if self.rank is not None:
            params = tuple(F.pad(p, (0, 0, 0, extra)) for p in self.parameters)
        elif self.diagonal:
            params = (F.pad(self.parameters[0], (0, extra)),)
        else:
            params = (F.pad(self.parameters[0], (0, extra, 0, extra)),)
        mask = None
        if self.mask is not None:
            ids = torch.arange(spec.units, device=self.mask.device) // spec.block_size
            mask = ids[:, None] == ids[None, :]
        return Latent(spec, params, mask)


@torch.no_grad()
def transfer(plan, layers, states):
    eligible = interfaces(plan, layers)
    for i, layer in enumerate(layers):
        cfg, op, stats = layer.transfer, layer.latent, layer.stats
        stats.transfer_rate = stats.transfer_proposal = 0.0
        if not cfg.enabled or not cfg.rate or i not in eligible:
            continue
        receivers = eligible[i]
        a = _matrix(layers, i, receivers, torch)
        eps = layer.learning.epsilon
        z = rows(states[plan.inputs + i])
        s = op.apply(z, transpose=not receivers)
        scale = s.abs().amax().clamp_min(sqrt(eps))
        s, z = s / scale, z / scale
        da, move = op.pair(s, z, a, s.square().sum() + eps / scale.square(), not receivers)
        relative = torch.linalg.vector_norm(da) / (torch.linalg.vector_norm(a) + eps)
        tau = layer.learning.tau * stats.control_scale
        rate = cfg.lambda_max * tau / (tau + relative) if cfg.adaptive else cfg.rate
        candidate = move(rate)
        if not torch.isfinite(candidate.norm()) or not torch.isfinite(relative):
            raise FloatingPointError("Nonfinite transfer proposal")
        _assign(layers, i, receivers, a + rate * da, torch)
        layer.latent = candidate
        stats.transfer_rate, stats.transfer_proposal = float(rate), float(relative)


@torch.no_grad()
def fold(plan, layers, fraction, indices, *, adaptive=False):
    fold_layers(plan, layers, fraction, indices, adaptive=adaptive, xp=torch)


@torch.no_grad()
def widen(plan, layers, index, width, rng):
    if (
        plan.inputs != 1
        or len(plan.groups) != len(layers)
        or any(
            type(layer.operation) is not Dense
            or plan.parents[i] != (i,)
            or len(layer.shape) != 1
            for i, layer in enumerate(layers)
        )
    ):
        raise ValueError("Growth requires an unshared vector dense chain")
    check_count("index", index, 0)
    if index >= len(layers):
        raise ValueError("Choose the input or a hidden width")
    old = plan.shapes[index][-1]
    check_count("width", width, old + 1)
    extra = width - old
    w = F.pad(layers[index].W, (0, 0, 0, extra))
    if index:
        src = layers[index - 1]
        if src.activation in ("softmax", "log_softmax"):
            raise ValueError("Widening a softmax axis would change the existing features")
        spec = replace(src.spec, units=width)
        latent = src.latent.expand(spec) if src.latent else None
        new_w = F.pad(src.W, (0, extra))
        new_b = F.pad(src.b, (0, extra)) if src.b is not None else None
        limit = sqrt(6 / (src.W.shape[0] + width))
        gen = torch.Generator(device=w.device).manual_seed(int(rng.integers(2**63 - 1)))
        if index == 1:
            new_w[:, old:].uniform_(-limit, limit, generator=gen)
        elif new_b is not None:
            new_b[old:].uniform_(-limit, limit, generator=gen)
        src.W, src.b, src.spec, src.latent = new_w, new_b, spec, latent
        src.shape, src.operation = (width,), Dense(spec)
    layers[index].W = w
    shapes = list(plan.shapes)
    shapes[index] = (width,)
    return replace(plan, shapes=tuple(shapes))
