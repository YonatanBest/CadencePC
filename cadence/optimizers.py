"""Backend-independent optimizers for Cadence's local energy gradients."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import isfinite

__all__ = ["Optimizer", "SGD", "Adagrad", "RMSprop", "Adam", "AdamW"]


def _nonnegative(name, value):
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _decay(name, value):
    if not 0 <= value < 1:
        raise ValueError(f"{name} must be in [0, 1)")


@dataclass(frozen=True)
class Optimizer(ABC):
    """Immutable settings. Each bound layer owns its own update history."""

    lr: float
    v_lr: float | None = field(default=None, kw_only=True)
    weight_decay: float = field(default=0.0, kw_only=True)

    def __post_init__(self):
        _nonnegative("lr", self.lr)
        if self.v_lr is not None:
            _nonnegative("v_lr", self.v_lr)
        _nonnegative("weight_decay", self.weight_decay)

    @abstractmethod
    def direction(self, param, grad, state, step):
        """Return a direction to subtract and new state, without mutating inputs."""


@dataclass(frozen=True)
class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum or Nesterov momentum."""

    lr: float = 0.01
    momentum: float = 0.0
    nesterov: bool = False

    def __post_init__(self):
        super().__post_init__()
        _decay("momentum", self.momentum)
        if not isinstance(self.nesterov, bool):
            raise TypeError("nesterov must be a boolean")
        if self.nesterov and not self.momentum:
            raise ValueError("Nesterov requires positive momentum")

    def direction(self, param, grad, state, step):
        if self.weight_decay:
            grad = grad + self.weight_decay * param
        if not self.momentum:
            return grad, ()
        velocity = grad if not state else grad + self.momentum * state[0]
        return (grad + self.momentum * velocity if self.nesterov else velocity), (velocity,)


@dataclass(frozen=True)
class Adagrad(Optimizer):
    """Scale each parameter by its accumulated squared gradients."""

    lr: float = 0.01
    eps: float = 1e-10

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.eps < float("inf"):
            raise ValueError("eps must be finite and positive")

    def direction(self, param, grad, state, step):
        if self.weight_decay:
            grad = grad + self.weight_decay * param
        total = (state[0] if state else 0) + grad * grad
        return grad / (total**0.5 + self.eps), (total,)


@dataclass(frozen=True)
class RMSprop(Optimizer):
    """Exponential moving average of squared gradients with optional momentum."""

    lr: float = 0.01
    alpha: float = 0.99
    eps: float = 1e-8
    momentum: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        _decay("alpha", self.alpha)
        _decay("momentum", self.momentum)
        if not 0 < self.eps < float("inf"):
            raise ValueError("eps must be finite and positive")

    def direction(self, param, grad, state, step):
        if self.weight_decay:
            grad = grad + self.weight_decay * param
        square = self.alpha * (state[0] if state else 0) + (1 - self.alpha) * grad * grad
        direction = grad / (square**0.5 + self.eps)
        if not self.momentum:
            return direction, (square,)
        velocity = direction + self.momentum * (state[1] if state else 0)
        return velocity, (square, velocity)


@dataclass(frozen=True)
class Adam(Optimizer):
    """Adam with bias correction and optional coupled weight decay."""

    lr: float = 0.001
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    def __post_init__(self):
        super().__post_init__()
        if len(self.betas) != 2:
            raise ValueError("betas must contain two coefficients")
        object.__setattr__(self, "betas", tuple(self.betas))
        for beta in self.betas:
            _decay("beta", beta)
        if not 0 < self.eps < float("inf"):
            raise ValueError("eps must be finite and positive")

    def _moments(self, grad, state, step):
        b1, b2 = self.betas
        m, v = state or (0, 0)
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad * grad
        direction = (m / (1 - b1**step)) / ((v / (1 - b2**step)) ** 0.5 + self.eps)
        return direction, (m, v)

    def direction(self, param, grad, state, step):
        if self.weight_decay:
            grad = grad + self.weight_decay * param
        return self._moments(grad, state, step)


@dataclass(frozen=True)
class AdamW(Adam):
    """Adam with decoupled weight decay."""

    weight_decay: float = field(default=0.01, kw_only=True)

    def direction(self, param, grad, state, step):
        direction, moments = self._moments(grad, state, step)
        return direction + self.weight_decay * param, moments


class _Step:
    """Stage one update per tensor, even if the local solver retries the step."""

    def __init__(self, optimizer, layer):
        self.optimizer = optimizer
        self.previous = layer.optimizer_state
        self.state = self.previous.copy()

    def _direction(self, key, param, grad):
        count, buffers = self.previous.get(key, (0, ()))
        direction, updated = self.optimizer.direction(param, grad, buffers, count + 1)
        if updated:
            self.state[key] = (count + 1, updated)
        return direction

    def task(self, params, steps):
        # Local task deltas point downhill. Latent directions use derivatives.
        return {k: -self._direction(k, params[k], -step) for k, step in steps.items()}

    def latent(self, params, grads):
        return tuple(
            self._direction(i, p, g) for i, (p, g) in enumerate(zip(params, grads, strict=True))
        )


def _begin_step(optimizer, layer):
    # Plain SGD already has a compact projected update for adaptive-rank V.
    if optimizer is None or (
        type(optimizer) is SGD and not optimizer.momentum and not optimizer.weight_decay
    ):
        return None
    return _Step(optimizer, layer)
