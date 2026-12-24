"""Pre-normalized self-attention and feedforward residual block."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from ..core.config import check_count
from .attention import SelfAttention


@dataclass(frozen=True)
class TransformerBlock(SelfAttention):
    """The parent supplies embeddings with any desired positional information."""

    ff_dim: int | None = None

    def output_shape(self, *shapes):
        if self.ff_dim is not None:
            check_count("ff_dim", self.ff_dim)
        return super().output_shape(*shapes)

    def initialize(self, rng, shape):
        params = super().initialize(rng, shape)
        d = shape[-1]
        f = self.ff_dim or 4 * d
        limit = sqrt(6 / (d + f))
        for index in (1, 2):
            params[f"scale{index}"] = np.ones(d)
            params[f"offset{index}"] = np.zeros(d)
        params.update(
            up=rng.uniform(-limit, limit, (d, f)),
            up_bias=np.zeros(f),
            down=rng.uniform(-limit, limit, (f, d)),
            down_bias=np.zeros(d),
        )
        return params

    def compute(self, inputs, params):
        import torch.nn.functional as F

        def norm(x, index):
            return F.layer_norm(
                x, (x.shape[-1],), params[f"scale{index}"], params[f"offset{index}"]
            )

        x = inputs[0]
        h = x + super().compute((norm(x, 1),), params)
        hidden = F.gelu(norm(h, 2) @ params["up"] + params["up_bias"])
        return h + hidden @ params["down"] + params["down_bias"]
