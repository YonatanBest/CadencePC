"""Optional PyTorch building blocks for composing custom Cadence predictors."""

from .core.torch_backend.cadence_pc import CadencePC
from .core.torch_backend.grouped import ResidualGroup
from .core.torch_backend.local_transform import LocalTransform
from .core.torch_backend.relaxation import (
    LocalGraph,
    chain_directions,
    precision_ratios,
    relu_head_directions,
)
from .layers.attention import multi_head_attention
from .layers.torch_blocks import CausalSelfAttention, FeedForward, TransformerBlock
from .mechanisms.gains import project_gain, transfer_gain
from .operations.embedding import add_positions
from .operations.torch_activations import Activation, activation, relu_change
from .operations.torch_normalization import RMSNorm, rms_norm
from .operations.torch_position import RotaryEmbedding

__all__ = [
    "Activation",
    "CadencePC",
    "CausalSelfAttention",
    "FeedForward",
    "LocalGraph",
    "LocalTransform",
    "RMSNorm",
    "ResidualGroup",
    "RotaryEmbedding",
    "TransformerBlock",
    "activation",
    "add_positions",
    "chain_directions",
    "multi_head_attention",
    "precision_ratios",
    "project_gain",
    "relu_change",
    "relu_head_directions",
    "rms_norm",
    "transfer_gain",
]
