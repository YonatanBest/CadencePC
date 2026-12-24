"""NumPy operation protocol and batch-first tensor utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import Layer

Array = NDArray[np.float64]
Shape = tuple[int, ...]
Inputs = tuple[Array, ...]
Parameters = dict[str, Array]


class Operation(ABC):
    """A reusable operation. All trainable arrays live in the supplied parameter dictionary.

    Methods must be pure. A training operation that mixes batch rows must set
    couples_examples. Derivatives act on the raw prediction, before the optional
    activation and latent map in spec.
    """

    spec: Layer | None = None
    requires_input = False
    couples_examples = False

    def bind(self, *shapes: Shape) -> Operation:
        """Resolve input-dependent operations once during graph compilation."""
        return self

    def for_batch(self, shape: Shape, size: int, rng: np.random.Generator) -> Operation:
        """Return a run-local operation for supervised relaxation and task trials."""
        return self

    def subset(self, keep: np.ndarray) -> Operation:
        """Align an operation's frozen randomness with the active examples."""
        return self

    def after_batch(self, inputs: Inputs) -> Operation:
        """Return an updated evaluation operation for an atomic training commit."""
        return self

    @abstractmethod
    def output_shape(self, *shapes: Shape) -> Shape:
        """Validate parent shapes and return the output shape, all excluding batch."""

    def initialize(self, rng: np.random.Generator, *shapes: Shape) -> Parameters:
        return {}

    @abstractmethod
    def forward(self, inputs: Inputs, params: Parameters) -> Array:
        """Return a batch of predictions."""

    @abstractmethod
    def feedback(self, inputs: Inputs, params: Parameters, delta: Array) -> Inputs:
        """Return one input Jacobian-transpose product per parent, in edge order."""

    def parameter_gradients(
        self, inputs: Inputs, params: Parameters, delta: Array
    ) -> Parameters:
        """Return parameter Jacobian-transpose products, summed over the whole batch."""
        if params:
            raise NotImplementedError("Trainable operations must implement parameter_gradients")
        return {}

    def parameter_response(
        self, inputs: Inputs, params: Parameters, direction: Parameters
    ) -> Array:
        """Return the prediction's directional derivative for adaptive learning."""
        raise NotImplementedError("Adaptive learning requires parameter_response")


def single_input(shapes: tuple[Shape, ...]) -> Shape:
    if len(shapes) != 1:
        raise ValueError("Expected exactly one parent")
    return shapes[0]


def rows(x: Array) -> Array:
    """Expose all feature vectors to a compact latent operator."""
    return x.reshape(-1, x.shape[-1])


def batch(data: ArrayLike, shape: Shape, name: str) -> Array:
    a = np.asarray(data, dtype=float)
    if a.shape[1:] != shape or not len(a):
        raise ValueError(f"{name} must have a nonempty batch followed by shape {shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a.copy()
