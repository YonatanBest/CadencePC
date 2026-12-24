"""Model-owned parameters, optional activation and last-axis latent transformation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.config import Layer, LearningConfig, TransferConfig
from ..core.losses import Loss
from ..core.numpy import Array, Inputs, Operation, Parameters, Shape, rows
from ..mechanisms.latent import Factors, make_latent
from ..operations.activations import activate, slope


@dataclass
class Diagnostics:
    """Last applied rates, pre-transfer task measurements and cumulative counts."""

    w_lr: float = 0.0
    v_lr: float = 0.0
    transfer_rate: float = 0.0
    transfer_proposal: float = 0.0
    last_consolidation_fraction: float = 0.0
    energy_before: float = 0.0
    energy_after: float = 0.0
    w_grad_norm: float = 0.0
    v_grad_norm: float = 0.0
    halvings: int = 0
    rejected_updates: int = 0
    nonfinite_trials: int = 0
    control_scale: float = 1.0
    progress: float = 0.0


class BoundLayer:
    """Bind a reusable operation to one set of trainable arrays and diagnostics."""

    def __init__(
        self,
        operation: Operation,
        inputs: tuple[Shape, ...],
        shape: Shape,
        *,
        output: bool,
        learning: LearningConfig,
        transfer: TransferConfig,
        rng: np.random.Generator,
        factor_rng: np.random.Generator,
    ):
        self.operation = operation
        self.shape = shape
        spec = operation.spec or Layer(shape[-1], use_v=False, bias=False, activation="linear")
        if spec.units != shape[-1]:
            raise ValueError("Layer units must match the operation's output feature width")
        self.spec = spec
        self.activation = spec.activation
        if self.activation == "auto":
            self.activation = "linear" if output else "tanh"
        if output and spec.use_v and self.activation != "linear":
            raise ValueError("Cadence requires a linear output for exact folding")
        self.learning = spec.learning or learning
        self.transfer = spec.transfer or transfer
        self.params = {
            name: np.array(p, dtype=float, copy=True)
            for name, p in operation.initialize(rng, *inputs).items()
        }
        if any(not p.size or not np.isfinite(p).all() for p in self.params.values()):
            raise ValueError("Parameters must be nonempty and finite")
        self.latent = make_latent(spec, factor_rng)
        self.stats = Diagnostics()
        self.optimizer_state = {}
        self.loss: Loss | None = None

    @property
    def W(self) -> Array:
        return self.params["W"]

    @W.setter
    def W(self, value: Array) -> None:
        self.params["W"] = value

    @property
    def b(self) -> Array | None:
        return self.params.get("b")

    @b.setter
    def b(self, value: Array | None) -> None:
        if value is None:
            self.params.pop("b", None)
        else:
            self.params["b"] = value

    @property
    def V(self) -> Array | None:
        """Dense diagnostic snapshot. W-only layers return None."""
        if self.latent is None:
            return None
        value = self.latent.apply(np.eye(self.spec.units))
        value.flags.writeable = False
        return value

    @property
    def rank(self) -> int | None:
        """Stored correction rank for factorized layers."""
        return self.latent.rank if isinstance(self.latent, Factors) else None

    @property
    def parameter_count(self) -> int:
        size = sum(p.size for p in self.params.values())
        return (
            size if self.latent is None else size + sum(a.size for a in self.latent.parameters)
        )

    @property
    def current_w_lr(self) -> float:
        return self.stats.w_lr

    @property
    def current_v_lr(self) -> float:
        return self.stats.v_lr

    @property
    def current_transfer_rate(self) -> float:
        return self.stats.transfer_rate

    def activate(self, x: Array) -> Array:
        return activate(self.activation, x)

    def slope(self, h: Array) -> Array | float:
        return slope(self.activation, h)

    def raw(self, *inputs: Array, params: Parameters | None = None) -> Array:
        value = np.asarray(
            self.operation.forward(inputs, self.params if params is None else params),
            dtype=float,
        )
        if value.shape != (len(inputs[0]), *self.shape):
            raise ValueError(f"Invalid prediction shape {value.shape} for {self.operation}")
        return value

    def forward(self, *inputs: Array, params: Parameters | None = None) -> Array:
        return self.activate(self.raw(*inputs, params=params))

    def feedback(self, inputs: Inputs, delta: Array) -> Inputs:
        feedback = self.operation.feedback(inputs, self.params, delta)
        if len(feedback) != len(inputs) or any(
            g.shape != x.shape for g, x in zip(feedback, inputs, strict=True)
        ):
            raise ValueError(f"Invalid feedback shapes for {self.operation}")
        return feedback

    def transform(self, x: Array, *, transpose: bool = False) -> Array:
        if self.latent is None:
            return x
        return self.latent.apply(rows(x), transpose).reshape(x.shape)

    def equilibrium(self, h: Array) -> Array:
        """Solve ZV = h exactly, only for diagnostics and consolidation checks."""
        if self.latent is None:
            return h
        return self.latent.solve(rows(h).T, transpose=True).T.reshape(h.shape)

    def install(self, candidate: BoundLayer) -> None:
        for name, p in self.params.items():
            p[...] = candidate.params[name]
        self.latent = candidate.latent
        self.stats = candidate.stats
        self.optimizer_state = candidate.optimizer_state
        self.operation = candidate.operation
