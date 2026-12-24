"""Multi-head scaled dot-product self-attention and cross-attention."""

from dataclasses import dataclass, field, replace
from math import sqrt

import numpy as np

from ..core.config import check_count
from ..core.initialization import initialize
from ..core.numpy import single_input
from ..core.torch import TorchOperation
from .dropout import inverted_mask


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

        b, t, d = query.shape
        k = d // self.heads

        def project(x, name):
            return (x @ params[name]).reshape(b, x.shape[1], self.heads, k).transpose(1, 2)

        scores = (project(query, "query") @ project(key, "key").transpose(-2, -1)) / sqrt(k)
        if self.causal:
            future = torch.ones((t, key.shape[1]), device=query.device, dtype=torch.bool).triu(
                1
            )
            scores = scores.masked_fill(future, -torch.inf)
        weights = scores.softmax(dim=-1)
        if self._mask is not None:
            mask = self._mask if torch.is_tensor(self._mask) else self._tensor(self._mask)
            weights = weights * mask
        heads = weights @ project(value, "value")
        return heads.transpose(1, 2).reshape(b, t, d) @ params["output"]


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
