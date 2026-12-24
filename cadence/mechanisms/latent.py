"""Latent maps V = I + D. Structured operators never store the identity."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import sqrt

import numpy as np

from ..core.config import Layer
from ..core.numpy import Array

Transform = Callable[[tuple[Array, ...], tuple[Array, ...]], tuple[Array, ...]]


def squared(x: Array) -> float:
    return float(np.sum(x * x))


@dataclass(frozen=True)
class Direction:
    """A local gradient, its linear response and a pure trial-step function."""

    norm: float
    response: Array
    trial: Callable[[float], Latent]


class Latent(ABC):
    """Operations on the correction in its stored coordinates."""

    @abstractmethod
    def offset(self, x: Array, transpose: bool = False) -> Array:
        """Multiply a row batch by D or D.T."""

    @abstractmethod
    def solve(self, rhs: Array, transpose: bool = False) -> Array:
        """Solve V X = rhs, optionally using V.T."""

    @abstractmethod
    def scaled(self, factor: float) -> Latent:
        """Replace D with factor * D."""

    @abstractmethod
    def direction(
        self,
        z: Array,
        error: Array,
        batch_size: int | None = None,
        transform: Transform | None = None,
    ) -> Direction:
        """Compute the local descent proposal at frozen inferred states."""

    @abstractmethod
    def pair(
        self, s: Array, z: Array, a: Array, denominator: float, transpose: bool
    ) -> tuple[Array, Callable[[float], Latent]]:
        """Return the unit receiving-weight change and paired latent step."""

    @property
    @abstractmethod
    def parameters(self) -> tuple[Array, ...]:
        """Stored correction arrays."""

    @abstractmethod
    def norm(self) -> float:
        """Frobenius norm of D."""

    def apply(self, x: Array, transpose: bool = False) -> Array:
        return x + self.offset(x, transpose)

    def project(self, radius: float) -> Latent:
        distance = self.norm()
        if not np.isfinite(distance):
            raise FloatingPointError("Nonfinite latent correction")
        return self.scaled(radius / distance) if distance > radius else self


@dataclass(frozen=True)
class Blocks(Latent):
    """One full block, independent scalar blocks, or a packed block diagonal.

    Each group has shape (number of blocks, block width, block width).
    The optional second group stores the short tail without padding.
    """

    groups: tuple[Array, ...]

    @property
    def parameters(self) -> tuple[Array, ...]:
        return self.groups

    def sections(self) -> Iterator[tuple[slice, Array]]:
        start = 0
        for g in self.groups:
            stop = start + g.shape[0] * g.shape[1]
            yield slice(start, stop), g
            start = stop

    @staticmethod
    def _pack(rows: Array, blocks: Array) -> Array:
        return rows.reshape(len(rows), *blocks.shape[:2]).swapaxes(0, 1)

    def offset(self, x: Array, transpose: bool = False) -> Array:
        out = np.empty_like(x)
        for section, g in self.sections():
            blocks = g.swapaxes(1, 2) if transpose else g
            values = self._pack(x[:, section], g) @ blocks
            out[:, section] = values.swapaxes(0, 1).reshape(len(x), -1)
        return out

    def solve(self, rhs: Array, transpose: bool = False) -> Array:
        out = np.empty_like(rhs)
        for section, g in self.sections():
            v = np.eye(g.shape[1]) + (g.swapaxes(1, 2) if transpose else g)
            solution = np.linalg.solve(v, rhs[section].reshape(*g.shape[:2], -1))
            out[section] = solution.reshape(-1, rhs.shape[1])
        return out

    def scaled(self, factor: float) -> Blocks:
        return Blocks(tuple(factor * g for g in self.groups))

    def norm(self) -> float:
        return sqrt(sum(squared(g) for g in self.groups))

    def direction(
        self,
        z: Array,
        error: Array,
        batch_size: int | None = None,
        transform: Transform | None = None,
    ) -> Direction:
        grads = []
        for section, g in self.sections():
            x = self._pack(z[:, section], g)
            y = self._pack(error[:, section], g)
            grads.append((x.swapaxes(1, 2) @ y) / (batch_size or len(z)))
        gradient = Blocks(transform(self.groups, tuple(grads)) if transform else tuple(grads))

        def trial(rate: float) -> Blocks:
            return Blocks(
                tuple(g - rate * dg for g, dg in zip(self.groups, gradient.groups, strict=True))
            )

        return Direction(gradient.norm(), gradient.offset(z), trial)

    def pair(
        self, s: Array, z: Array, a: Array, denominator: float, transpose: bool
    ) -> tuple[Array, Callable[[float], Blocks]]:
        da = np.empty_like(a)
        changes = []
        for section, g in self.sections():
            x = self._pack(s[:, section], g)
            q = g.swapaxes(1, 2) if transpose else g
            # Z-S = -ZD. Restrict both sides of the pair to the same blocks.
            residual = -(self._pack(z[:, section], g) @ q)
            k = (x.swapaxes(1, 2) @ residual) / denominator
            da[section] = (k @ a[section].reshape(*g.shape[:2], -1)).reshape(-1, a.shape[1])
            dq = -(x.swapaxes(1, 2) @ (x @ q)) / denominator
            changes.append(dq.swapaxes(1, 2) if transpose else dq)

        def move(rate: float) -> Blocks:
            return Blocks(
                tuple(g + rate * dg for g, dg in zip(self.groups, changes, strict=True))
            )

        return da, move


@dataclass(frozen=True)
class Factors(Latent):
    """D = left @ right.T. Fixed rank learns factors, auto rank projects D."""

    left: Array
    right: Array
    spec: Layer

    @property
    def parameters(self) -> tuple[Array, Array]:
        return self.left, self.right

    @property
    def rank(self) -> int:
        return self.left.shape[1]

    def _oriented(self, transpose: bool) -> tuple[Array, Array]:
        return (self.right, self.left) if transpose else self.parameters

    def offset(self, x: Array, transpose: bool = False) -> Array:
        u, b = self._oriented(transpose)
        return (x @ u) @ b.T

    def solve(self, rhs: Array, transpose: bool = False) -> Array:
        if not self.rank:
            return rhs.copy()
        u, b = self._oriented(transpose)
        return rhs - u @ np.linalg.solve(np.eye(self.rank) + b.T @ u, b.T @ rhs)

    def norm(self) -> float:
        u, b = self.parameters
        return sqrt(float(np.maximum(np.sum((u.T @ u) * (b.T @ b)), 0)))

    def distance(self, other: Factors) -> float:
        # Compact QR also works when a projected step changed the factor width.
        left = np.column_stack((self.left, other.left))
        right = np.column_stack((self.right, -other.right))
        return float(
            np.linalg.norm(np.linalg.qr(left, mode="r") @ np.linalg.qr(right, mode="r").T)
        )

    def scaled(self, factor: float) -> Factors:
        if factor == 0 and self.spec.rank == "auto":
            return Factors(self.left[:, :0].copy(), self.right[:, :0].copy(), self.spec)
        return Factors(self.left, self.right * factor, self.spec)

    def _truncate(self, z: Array, error: Array, rate: float) -> Factors:
        d = self.spec.units
        thin = self.rank + len(z) < d
        if thin:
            ql, rl = np.linalg.qr(np.column_stack((self.left, z.T)))
            qr, rr = np.linalg.qr(np.column_stack((self.right, -rate * error.T)))
            return self._compress(rl @ rr.T, ql, qr)
        return self._compress(self.left @ self.right.T - rate * (z.T @ error))

    def _compress(
        self, core: Array, ql: Array | None = None, qr: Array | None = None
    ) -> Factors:
        if not np.isfinite(core).all():
            raise FloatingPointError("Nonfinite rank proposal")
        u, s, vt = np.linalg.svd(core, full_matrices=False)
        if s[0] <= np.finfo(float).eps:
            return self.scaled(0)
        cumulative = np.cumsum((s / s[0]) ** 2)
        target = self.spec.rank_energy * cumulative[-1]
        cap = max(1, int(self.spec.units * self.spec.rank_budget / 2))
        r = min(cap, int(np.searchsorted(cumulative, target)) + 1)
        left, right = u[:, :r].copy(), vt[:r].T * s[:r]
        if ql is not None and qr is not None:
            left, right = ql @ left, qr @ right
        return Factors(left, right, self.spec)

    def direction(
        self,
        z: Array,
        error: Array,
        batch_size: int | None = None,
        transform: Transform | None = None,
    ) -> Direction:
        n = batch_size or len(z)
        if self.spec.rank == "auto":
            if transform:
                # The factor basis and rank change after SVD. Keep optimizer
                # history in the fixed coordinates of the correction instead.
                correction = self.left @ self.right.T
                (g,) = transform((correction,), (z.T @ error / n,))
                return Direction(
                    sqrt(squared(g)), z @ g, lambda rate: self._compress(correction - rate * g)
                )
            # Projected SGD can create a new direction from rank zero.
            if len(z) < self.spec.units:
                h = ((z @ z.T) @ error) / n
                norm = sqrt(float(np.maximum(0, np.sum(error * h) / n)))
            else:
                g = (z.T @ error) / n
                norm, h = sqrt(squared(g)), z @ g
            return Direction(norm, h, lambda rate: self._truncate(z, error, rate / n))

        u, b = self.parameters
        gu, gb = z.T @ (error @ b) / n, error.T @ (z @ u) / n
        if transform:
            gu, gb = transform(self.parameters, (gu, gb))
        response = (z @ gu) @ b.T + (z @ u) @ gb.T
        return Direction(
            sqrt(squared(gu) + squared(gb)),
            response,
            lambda rate: Factors(u - rate * gu, b - rate * gb, self.spec),
        )

    def pair(
        self, s: Array, z: Array, a: Array, denominator: float, transpose: bool
    ) -> tuple[Array, Callable[[float], Factors]]:
        u, b = self._oriented(transpose)
        da = -((s.T @ (z @ u)) @ (b.T @ a)) / denominator
        du = -(s.T @ (s @ u)) / denominator

        def move(rate: float) -> Factors:
            updated = u + rate * du
            return (
                Factors(b, updated, self.spec) if transpose else Factors(updated, b, self.spec)
            )

        return da, move


def make_latent(spec: Layer, rng: np.random.Generator) -> Latent | None:
    """Initialize at identity. A W-only layer allocates no latent arrays."""
    if not spec.use_v:
        return None
    d = spec.units
    if spec.rank is not None:
        if spec.rank == "auto":
            left = np.empty((d, 0))
        else:
            left = np.linalg.qr(rng.normal(size=(d, spec.rank)))[0]
        return Factors(left, np.zeros_like(left), spec)
    size = {"full": d, "diagonal": 1, "block": min(d, spec.block_size)}[spec.structure]
    count, tail = divmod(d, size)
    groups = [np.zeros((count, size, size))]
    if tail:
        groups.append(np.zeros((1, tail, tail)))
    return Blocks(tuple(groups))


def expand(op: Latent | None, spec: Layer) -> Latent | None:
    """Embed an existing correction into the top left of a wider one."""
    if op is None:
        return None
    if isinstance(op, Factors):
        padding = ((0, spec.units - op.spec.units), (0, 0))
        return Factors(np.pad(op.left, padding), np.pad(op.right, padding), spec)
    widened = make_latent(spec, np.random.default_rng(0))
    assert isinstance(op, Blocks) and isinstance(widened, Blocks)
    old = (block for group in op.groups for block in group)
    new = (block for group in widened.groups for block in group)
    for source, dest in zip(old, new, strict=False):
        dest[: len(source), : len(source)] = source
    return widened
