"""Local parameter directions for a single additive predictor, never its parent."""

import torch
from torch import nn

from ...operations.torch_normalization import RMSNorm, rms_norm
from .local import rows


def linear_directions(layer, inputs, signal):
    """Unnormalized directions. LocalGraph averages all uses of each weight once."""
    d = rows(signal)
    yield layer.weight, d.T @ rows(inputs)
    if layer.bias is not None:
        yield layer.bias, d.sum(0)


def autograd_prediction(module, inputs):
    """Run once with isolated parameter leaves, even under torch.inference_mode.

    Retaining only this call's graph preserves dropout and other stochastic choices.
    No graph of input states, changes of V, or inference rounds is constructed.
    """
    if not isinstance(module, nn.Module):
        raise TypeError("local_autograd requires an nn.Module")
    with torch.inference_mode(False), torch.enable_grad():
        args = tuple(x.detach().clone() for x in inputs)
        params = dict(module.named_parameters())
        # Cadence weights often have requires_grad=False. Leave the original
        # flags, identities and .grad fields alone, including for tied weights.
        leaves = {name: p.detach().clone().requires_grad_() for name, p in params.items()}
        buffers = {name: b.detach().clone() for name, b in module.named_buffers()}
        value = torch.func.functional_call(module, (leaves, buffers), args)
        if not isinstance(value, torch.Tensor):
            raise TypeError("A group predictor must return one tensor")

    def directions(error):
        if not leaves or not value.requires_grad:
            return
        with torch.inference_mode(False):
            gradients = torch.autograd.grad(
                value, tuple(leaves.values()), error.detach().clone(), allow_unused=True
            )
        for p, d in zip(params.values(), gradients, strict=True):
            if d is not None:
                yield p, d.detach()

    return value.detach(), directions


def activation_slope(name, raw, value):
    """Closed-form slopes at the forward inputs of a grouped feature layer."""
    if name == "linear":
        return 1.0
    if name == "relu":
        return raw > 0
    if name == "gelu":
        return (
            torch.special.ndtr(raw) + raw * (-0.5 * raw.square()).exp() / (2 * torch.pi) ** 0.5
        )
    if name == "tanh":
        return 1 - value.square()
    if name == "sigmoid":
        return value * (1 - value)
    if name in ("silu", "swish"):
        sigmoid = raw.sigmoid()
        return sigmoid * (1 + raw * (1 - sigmoid))
    raise ValueError(f"No analytical slope for {name!r}. Select local_autograd.")


def norm_directions(norm, inputs, signal):
    """The normalization is the first operation, so only parameter directions leave it."""
    if isinstance(norm, RMSNorm):
        normalized = rms_norm(inputs, torch.finfo(inputs.dtype).eps)
    elif isinstance(norm, nn.LayerNorm) and norm.normalized_shape == (inputs.size(-1),):
        normalized = nn.functional.layer_norm(inputs, norm.normalized_shape, eps=norm.eps)
    else:
        raise TypeError("Use RMSNorm, last-axis LayerNorm or local_autograd")
    if norm.weight is not None:
        yield norm.weight, rows(signal * normalized).sum(0)
    if getattr(norm, "bias", None) is not None:
        yield norm.bias, rows(signal).sum(0)
