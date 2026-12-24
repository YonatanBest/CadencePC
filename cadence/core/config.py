"""Public graph and solver configuration. All settings are immutable and safe to reuse."""

from dataclasses import KW_ONLY, dataclass
from math import isfinite
from numbers import Integral
from typing import Literal, get_args

from .initialization import INITIALIZERS

PredictionMode = Literal["one_pass", "multi_pass"]
Activation = Literal[
    "auto",
    "linear",
    "tanh",
    "relu",
    "sigmoid",
    "gelu",
    "softmax",
    "log_softmax",
    "leaky_relu",
    "elu",
    "selu",
    "silu",
    "swish",
    "mish",
    "softplus",
    "softsign",
    "hard_sigmoid",
    "hard_swish",
    "relu6",
]
ACTIVATIONS = frozenset(get_args(Activation))


def check_count(name: str, value: int, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def check_fraction(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class InferenceConfig:
    """State optimization. Adaptive T can retire independent examples separately."""

    steps: int = 30
    step_size: float = 0.15
    momentum: float = 0.8
    init: Literal["auto", "forward", "random", "zeros"] = "auto"
    noise_std: float = 0.25
    adaptive_t: bool = False
    tolerance: float = 0.001
    check_every: int = 2
    min_steps: int = 0
    patience: int = 2

    def __post_init__(self) -> None:
        check_count("steps", self.steps, 0)
        check_count("min_steps", self.min_steps, 0)
        check_count("check_every", self.check_every)
        check_count("patience", self.patience)
        if self.min_steps > self.steps:
            raise ValueError("min_steps exceeds the step budget")
        if self.init not in ("auto", "forward", "random", "zeros"):
            raise ValueError("Unknown state initialization")
        if not 0 < self.step_size < float("inf") or not 0 <= self.momentum < 1:
            raise ValueError("Use a positive finite step size and momentum in [0, 1)")
        if not 0 <= self.noise_std < float("inf"):
            raise ValueError("noise_std must be finite and nonnegative")
        check_fraction("tolerance", self.tolerance)


@dataclass(frozen=True, kw_only=True)
class LearningConfig:
    """The two task learning rates and local safeguards for adaptive steps."""

    w_lr: float = 0.02
    v_lr: float = 0.1
    adaptive_w_lr: bool = False
    adaptive_v_lr: bool = False
    q_w: float = 0.2
    q_v: float = 0.4
    tau: float = 0.02
    epsilon: float = 1e-12
    max_halvings: int = 8
    adaptive_controls: bool = False
    l1: float = 0.0
    l2: float = 0.0
    weight_decay: float = 0.0
    clip_norm: float | None = None

    def __post_init__(self) -> None:
        if self.clip_norm is not None and (not isfinite(self.clip_norm) or self.clip_norm <= 0):
            raise ValueError("clip_norm must be finite and positive")
        for rate in (self.w_lr, self.v_lr, self.l1, self.l2, self.weight_decay):
            if not isfinite(rate) or rate < 0:
                raise ValueError("Task rates must be finite and nonnegative")
        check_fraction("q_w", self.q_w)
        check_fraction("q_v", self.q_v)
        if not 0 < self.tau <= 1 or not 0 < self.epsilon < float("inf"):
            raise ValueError("Use tau in (0, 1] and a finite positive epsilon")
        check_count("max_halvings", self.max_halvings, 0)


@dataclass(frozen=True, kw_only=True)
class TransferConfig:
    """Move latent corrections into the receiving weights after each batch."""

    enabled: bool = False
    rate: float = 0.1
    adaptive: bool = False
    lambda_max: float = 1.0

    def __post_init__(self) -> None:
        check_fraction("rate", self.rate)
        check_fraction("lambda_max", self.lambda_max)


@dataclass(frozen=True, kw_only=True)
class ConsolidationConfig:
    """Fold every N training batches. Adaptive folds use fraction as a ceiling."""

    every: int | None = None
    fraction: float = 0.1
    adaptive: bool = False

    def __post_init__(self) -> None:
        if self.every is not None:
            check_count("every", self.every)
        check_fraction("fraction", self.fraction)
        if not isinstance(self.adaptive, bool):
            raise TypeError("adaptive must be a boolean")


@dataclass(frozen=True)
class Layer:
    """A dense layer specification. The model infers its input width.

    Use rank="auto" or a positive integer for a factorized correction.
    A layer-specific learning or transfer config replaces the model default.
    """

    units: int
    _: KW_ONLY
    use_v: bool = True
    activation: Activation = "auto"
    bias: bool = True
    initializer: str = "xavier_uniform"
    bias_initializer: str = "zeros"
    rank: int | Literal["auto"] | None = None
    rank_energy: float = 0.99
    rank_budget: float = 0.5
    structure: Literal["full", "diagonal", "block"] = "full"
    block_size: int = 4
    radius: float = 0.5
    learning: LearningConfig | None = None
    transfer: TransferConfig | None = None

    def __post_init__(self) -> None:
        check_count("units", self.units)
        check_count("block_size", self.block_size)
        if not isinstance(self.use_v, bool) or not isinstance(self.bias, bool):
            raise TypeError("use_v and bias must be booleans")
        if self.initializer not in INITIALIZERS or self.bias_initializer not in INITIALIZERS:
            raise ValueError("Unknown weight or bias initializer")
        if self.activation not in ACTIVATIONS:
            raise ValueError("Unknown activation")
        if self.structure not in ("full", "diagonal", "block"):
            raise ValueError("Unknown latent structure")
        if not self.use_v and (self.rank is not None or self.structure != "full"):
            raise ValueError("Latent options require use_v=True")
        if self.rank is not None:
            if self.structure != "full":
                raise ValueError("Choose rank or a structured map, not both")
            if self.rank != "auto":
                check_count("rank", self.rank)
                if self.rank > self.units:
                    raise ValueError("rank exceeds layer width")
        if not 0 < self.rank_energy <= 1 or not 0 < self.rank_budget <= 1:
            raise ValueError("Rank energy and budget must be in (0, 1]")
        if not 0 <= self.radius < 1:
            raise ValueError("radius must be in [0, 1)")
