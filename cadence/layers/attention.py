"""Multi-head scaled dot-product self-attention and cross-attention."""

from dataclasses import dataclass, field, replace
from math import sqrt

import numpy as np

from ..core.config import check_count
from ..core.initialization import initialize
from ..core.numpy import single_input
from ..core.torch import TorchOperation
from .dropout import inverted_mask


def multi_head_attention(
    query,
    key,
    value,
    heads,
    *,
    causal=False,
    dropout_mask=None,
    fused=False,
    return_weights=False,
):
    """Attend over projected (batch, time, width) tensors and merge the heads.

    Leave fused off for local forward-mode derivatives or a fixed dropout mask.
    return_weights=True exposes the per-head weights used for the mixture.
    Query length can differ from key/value length for cross-attention.
    """
    import torch

    check_count("heads", heads)
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("Attention expects (batch, time, width) tensors")
    batch, length, width = query.shape
    if width % heads or key.shape != value.shape or key.shape != (batch, key.shape[1], width):
        raise ValueError("Incompatible attention dimensions or head count")
    size = width // heads

    def split(x):
        return x.reshape(batch, x.shape[1], heads, size).transpose(1, 2)

    q, k, v = map(split, (query, key, value))
    if fused and dropout_mask is None and not return_weights:
        result = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
    else:
        scores = (q @ k.transpose(-2, -1)) / sqrt(size)
        if causal:
            future = torch.ones(scores.shape[-2:], device=query.device, dtype=torch.bool)
            scores = scores.masked_fill(future.triu(1), -torch.inf)
        weights = scores.softmax(dim=-1)
        if dropout_mask is not None:
            weights = weights * dropout_mask
        result = weights @ v
    merged = result.transpose(1, 2).reshape(batch, length, width)
    return (merged, weights) if return_weights else merged


@dataclass(frozen=True)
class SelfAttention(TorchOperation):
    """Infer the model width from the feature dimension."""

    heads: int = 1
    causal: bool = False
    dropout: float = field(default=0.0, kw_only=True)
    _mask: np.ndarray | None = field(default=None, repr=False, compare=False, kw_only=True)

    def _key_length(self, shape):
        return shape[0]

    def for_batch(self, shape, size, rng):
        if not self.dropout:
            return self
        mask_shape = (size, self.heads, shape[0], self._key_length(shape))
        return replace(self, _mask=inverted_mask(rng, mask_shape, self.dropout))

    def subset(self, keep):
        return self if self._mask is None else replace(self, _mask=self._mask[keep])

    def output_shape(self, *shapes):
        shape = single_input(shapes)
        check_count("heads", self.heads)
        if not 0 <= self.dropout < 1:
            raise ValueError("Attention dropout must be in [0,1)")
        if len(shape) != 2 or shape[-1] % self.heads:
            raise ValueError(
                "Attention requires (time, features) with features divisible by heads"
            )
        return shape

    def initialize(self, rng, shape):
        return self._projections(rng, shape, shape, shape)

    @staticmethod
    def _projections(rng, query, key, value):
        d = query[-1]
        widths = {"query": d, "key": key[-1], "value": value[-1], "output": d}
        return {name: initialize(rng, (width, d)) for name, width in widths.items()}

    def compute(self, inputs, params):
        x = inputs[0]
        return self._attend(x, x, x, params)

    def _attend(self, query, key, value, params):
        import torch

        mask = self._mask
        if mask is not None and not torch.is_tensor(mask):
            mask = self._tensor(mask)
        context = multi_head_attention(
            query @ params["query"],
            key @ params["key"],
            value @ params["value"],
            self.heads,
            causal=self.causal,
            dropout_mask=mask,
        )
        return context @ params["output"]


@dataclass(frozen=True)
class CrossAttention(SelfAttention):
    """Use (query, memory) or separate (query, key, value) graph parents."""

    _length: int | None = field(default=None, repr=False, kw_only=True)

    def output_shape(self, *shapes):
        if len(shapes) not in (2, 3) or any(len(s) != 2 for s in shapes):
            raise ValueError("CrossAttention expects two or three (time, features) parents")
        if shapes[1][0] != shapes[-1][0]:
            raise ValueError("Key and value lengths must match")
        return super().output_shape(shapes[0])

    def bind(self, *shapes):
        self.output_shape(*shapes)
        return replace(self, _length=shapes[1][0])

    def _key_length(self, shape):
        if self._length is None:
            raise ValueError("Bind CrossAttention to parent shapes before sampling dropout")
        return self._length

    def initialize(self, rng, *shapes):
        return self._projections(rng, shapes[0], shapes[1], shapes[-1])

    def compute(self, inputs, params):
        return self._attend(inputs[0], inputs[1], inputs[-1], params)
