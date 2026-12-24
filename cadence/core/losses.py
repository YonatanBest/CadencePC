"""Supervised readout losses. Return per-example values and negative score derivatives."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..operations.activations import log_softmax, sigmoid
from .numpy import rows


@dataclass(frozen=True)
class Loss:
    """Non-quadratic objectives act on the local equilibrium readout. CE and BCE take logits."""

    name: str = "mse"
    delta: float = 1.0

    def __post_init__(self):
        if self.name not in (
            "mse",
            "mae",
            "huber",
            "cross_entropy",
            "binary_cross_entropy",
            "kl_divergence",
        ):
            raise ValueError(f"Unknown loss {self.name!r}")
        if not isfinite(self.delta) or self.delta <= 0:
            raise ValueError("Huber delta must be finite and positive")

    @property
    def logits(self):
        return self.name in ("cross_entropy", "binary_cross_entropy", "kl_divergence")

    def targets(self, value, shape):
        y = np.asarray(value, dtype=float)
        if self.name == "cross_entropy" and y.ndim == len(shape) and y.shape[1:] == shape[:-1]:
            if np.any((y < 0) | (y >= shape[-1]) | (y != np.floor(y))):
                raise ValueError("Class indices must be integers within the output width")
            labels = np.zeros((*y.shape, shape[-1]))
            np.put_along_axis(labels, y.astype(np.intp)[..., None], 1.0, axis=-1)
            return labels
        if shape[-1] == 1 and y.ndim == len(shape) and y.shape[1:] == shape[:-1]:
            y = y[..., None]
        if self.logits:
            if y.shape[1:] != shape or np.any((y < 0) | (y > 1)):
                raise ValueError("Expected target probabilities with the output shape")
            if self.name != "binary_cross_entropy" and not np.allclose(y.sum(axis=-1), 1):
                raise ValueError("Class probabilities must sum to one")
        return y

    def evaluate(self, scores, target):
        """Sum features and positions per example. Normalize by batch only in the learner."""
        if self.name == "binary_cross_entropy":
            terms = np.logaddexp(0, scores) - target * scores
            direction = target - sigmoid(scores)
        elif self.name in ("cross_entropy", "kl_divergence"):
            logs = log_softmax(scores)
            terms = -target * logs
            if self.name == "kl_divergence":
                terms += target * np.log(np.where(target > 0, target, 1))
            direction = target - target.sum(axis=-1, keepdims=True) * np.exp(logs)
        else:
            diff = target - scores
            if self.name == "mae":
                terms, direction = np.abs(diff), np.sign(diff)
            elif self.name == "huber":
                direction = np.clip(diff, -self.delta, self.delta)
                terms = direction * (diff - 0.5 * direction)
            else:
                terms, direction = 0.5 * diff**2, diff
        return terms.reshape(len(scores), -1).sum(1), direction

    def readout(self, prediction, target, latent):
        # P = H V^-1. For D = -dL/dP, local descent uses D V^-T for H
        # and -P.T (D V^-T) for V. Solve systems without forming inverses.
        p = prediction
        if latent is not None:
            p = latent.solve(rows(prediction).T, transpose=True).T.reshape(prediction.shape)
        values, direction = self.evaluate(p, target)
        if latent is not None:
            direction = latent.solve(rows(direction).T).T.reshape(p.shape)
        return values, direction, p
