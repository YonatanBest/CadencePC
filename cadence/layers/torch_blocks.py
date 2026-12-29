"""Composable PyTorch branches with forward and grouped prediction-error rules."""

import torch
from torch import nn

from ..core.torch_backend.group_learning import (
    activation_slope,
    linear_directions,
    norm_directions,
)
from ..core.torch_backend.local import AttentionLayout
from ..core.torch_backend.local_transform import LocalTransform
from ..operations.torch_activations import activation as activate
from ..operations.torch_normalization import RMSNorm
from ..operations.torch_position import RotaryEmbedding
from .attention import multi_head_attention


def _mask(dropout, x):
    if dropout is not None and dropout.training and dropout.p:
        return dropout(torch.ones_like(x))
    return 1.0


class FeedForward(nn.Module):
    """Two projections and an activation. The caller owns the residual connection."""

    def __init__(self, up, down, *, activation="gelu", norm=None, dropout=None):
        super().__init__()
        if type(up) is not nn.Linear or type(down) is not nn.Linear:
            raise TypeError("Expected two linear projections")
        if up.out_features != down.in_features:
            raise ValueError("Incompatible hidden widths")
        self.up, self.down = up, down
        self.activation, self.norm, self.dropout = activation, norm, dropout

    def forward(self, x):
        z = self.up(x if self.norm is None else self.norm(x))
        h = activate(self.activation, z)
        out = self.down(h if self.dropout is None else self.dropout(h))
        return out if self.dropout is None else self.dropout(out)

    @torch.no_grad()
    def local_prediction(self, x):
        inputs = x if self.norm is None else self.norm(x)
        raw = self.up(inputs)
        hidden = activate(self.activation, raw)
        hidden_mask = _mask(self.dropout, hidden)
        projected = hidden * hidden_mask
        out = self.down(projected)
        output_mask = _mask(self.dropout, out)

        def directions(error):
            e = error * output_mask
            yield from linear_directions(self.down, projected, e)
            signal = (
                (e @ self.down.weight)
                * hidden_mask
                * activation_slope(self.activation, raw, hidden)
            )
            yield from linear_directions(self.up, inputs, signal)
            if self.norm is not None:
                yield from norm_directions(self.norm, x, signal @ self.up.weight)

        return out * output_mask, directions


class CausalSelfAttention(nn.Module):
    """Causal attention branch with packed or separate Q/K/V and optional RoPE."""

    def __init__(self, qkv, out, heads, *, rotary=None, norm=None, dropout=None):
        super().__init__()
        self.packed = isinstance(qkv, nn.Linear)
        layers = [qkv] if self.packed else list(qkv)
        if type(out) is not nn.Linear or any(type(p) is not nn.Linear for p in layers):
            raise TypeError("Expected linear attention projections")
        if not isinstance(heads, int) or heads < 1 or out.in_features % heads:
            raise ValueError("Attention width must be divisible by a positive head count")
        width = out.in_features
        if (not self.packed and len(layers) != 3) or any(
            p.in_features != layers[0].in_features
            or p.out_features != (3 * width if self.packed else width)
            for p in layers
        ):
            raise ValueError("Incompatible Q/K/V projections")
        if isinstance(rotary, RotaryEmbedding) and rotary.head_dim != width // heads:
            raise ValueError("Rotary width must equal the per-head width")
        self.qkv = qkv if self.packed else nn.ModuleList(layers)
        self.out, self.heads = out, heads
        self.rotary, self.norm, self.dropout = rotary, norm, dropout

    def _project(self, inputs):
        if self.packed:
            q, k, v = self.qkv(inputs).chunk(3, -1)
        else:
            q, k, v = (layer(inputs) for layer in self.qkv)
        if self.rotary is not None:
            q, k = self.rotary(q), self.rotary(k)
        return q, k, v

    def forward(self, x):
        q, k, v = self._project(x if self.norm is None else self.norm(x))
        context = multi_head_attention(q, k, v, self.heads, causal=True)
        out = self.out(context)
        return out if self.dropout is None else self.dropout(out)

    @torch.no_grad()
    def local_prediction(self, x):
        inputs = x if self.norm is None else self.norm(x)
        q, k, v = self._project(inputs)
        context, probs = multi_head_attention(
            q, k, v, self.heads, causal=True, return_weights=True
        )
        out = self.out(context)
        mask = _mask(self.dropout, out)
        layout = AttentionLayout(self.heads, self.rotary)
        q, k, v = map(layout.split, (q, k, v))

        def directions(error):
            e = error * mask
            yield from linear_directions(self.out, context, e)
            incoming = layout.split(e @ self.out.weight)
            dp = incoming @ v.transpose(-1, -2)
            # Causal entries with probability zero stay zero in the softmax VJP.
            ds = probs * (dp - (dp * probs).sum(-1, True)) * q.size(-1) ** -0.5
            signals = (
                layout.join(ds @ k, True),
                layout.join(ds.transpose(-1, -2) @ q, True),
                layout.join(probs.transpose(-1, -2) @ incoming),
            )
            pairs = (
                ((self.qkv, torch.cat(signals, -1)),)
                if self.packed
                else zip(self.qkv, signals, strict=True)
            )
            norm_error = 0
            for layer, signal in pairs:
                yield from linear_directions(layer, inputs, signal)
                if self.norm is not None:
                    norm_error = norm_error + signal @ layer.weight
            if self.norm is not None:
                yield from norm_directions(self.norm, x, norm_error)

        return out * mask, directions


class TransformerBlock(nn.Module):
    """Pre-normalized decoder block with a choice of local rules per branch.

    forward(x) gives the feedforward prediction. add_to(graph, state) builds
    the corresponding training graph, with a separate residual state per branch.
    """

    def __init__(
        self,
        width,
        heads,
        *,
        hidden_width=None,
        rotary=None,
        normalization="rms",
        activation="gelu",
        bias=True,
        dropout=0.0,
        packed=True,
        attention_gain=None,
        mlp_gain=None,
    ):
        super().__init__()
        if normalization not in (None, "rms", "layer"):
            raise ValueError("Expected rms, layer or None for normalization")
        for gain in (attention_gain, mlp_gain):
            if gain is not None and (
                not isinstance(gain, LocalTransform) or gain.spec.units != width
            ):
                raise ValueError("Expected a LocalTransform matching the residual width")

        def norm():
            if normalization is None:
                return None
            return RMSNorm(width) if normalization == "rms" else nn.LayerNorm(width)

        hidden = 4 * width if hidden_width is None else hidden_width
        qkv = (
            nn.Linear(width, 3 * width, bias=bias)
            if packed
            else [nn.Linear(width, width, bias=bias) for _ in range(3)]
        )
        self.attention = CausalSelfAttention(
            qkv,
            nn.Linear(width, width, bias=bias),
            heads,
            norm=norm(),
            rotary=rotary,
            dropout=nn.Dropout(dropout),
        )
        self.mlp = FeedForward(
            nn.Linear(width, hidden, bias=bias),
            nn.Linear(hidden, width, bias=bias),
            norm=norm(),
            activation=activation,
            dropout=nn.Dropout(dropout),
        )
        self.attention_gain, self.mlp_gain = attention_gain, mlp_gain

    def forward(self, x):
        x = x + self.attention(x)
        if self.attention_gain is not None:
            x = self.attention_gain(x)
        x = x + self.mlp(x)
        return x if self.mlp_gain is None else self.mlp_gain(x)

    def add_to(
        self,
        graph,
        parent,
        *,
        attention_rule="prediction_error",
        mlp_rule="prediction_error",
        derivative="analytical",
    ):
        """Rules are prediction_error, oja, frozen or stagewise."""
        rules = (attention_rule, mlp_rule)
        if any(
            rule not in ("stagewise", "oja", "frozen", "prediction_error") for rule in rules
        ):
            raise ValueError("Unknown attention or MLP learning rule")
        if derivative not in ("analytical", "local_autograd"):
            raise ValueError("Expected analytical or local_autograd")
        if derivative == "local_autograd" and "prediction_error" not in rules:
            raise ValueError("local_autograd requires a prediction_error branch")

        def options(rule):
            if rule == "stagewise":
                return {}
            return dict(grouped=True, learning_rule=rule)

        a, m = self.attention, self.mlp
        if attention_rule == "prediction_error":
            h = graph.residual_branch(
                parent, a, gain=self.attention_gain, derivative=derivative
            )
        else:
            h = graph.residual_attention(
                parent,
                a.qkv,
                a.out,
                a.heads,
                rotary=a.rotary,
                norm=a.norm,
                dropout=a.dropout,
                gain=self.attention_gain,
                **options(attention_rule),
            )
        if mlp_rule == "prediction_error":
            return graph.residual_branch(h, m, gain=self.mlp_gain, derivative=derivative)
        return graph.residual_mlp(
            h,
            m.up,
            m.down,
            activation=m.activation,
            norm=m.norm,
            dropout=m.dropout,
            gain=self.mlp_gain,
            **options(mlp_rule),
        )
