"""Tensor operations and compatibility imports for the original operation API."""

from ..core.config import Layer
from ..core.numpy import Inputs, Operation, Parameters, Shape
from ..layers.convolution import Conv2D
from ..layers.dense import Dense
from .activations import GLU, Activation, PReLU, SwiGLU
from .embedding import Embedding, PositionalEncoding
from .normalization import (
    BatchNorm,
    BatchNorm1D,
    BatchNorm2D,
    BatchNorm3D,
    GroupNorm,
    InstanceNorm,
    LayerNorm,
    RMSNorm,
)
from .tensor import (
    Add,
    Concat,
    Flatten,
    Mean,
    Multiply,
    Permute,
    Reshape,
    Select,
    Stack,
    Unflatten,
)

__all__ = [
    "PositionalEncoding",
    "Mean",
    "Reshape",
    "Unflatten",
    "Stack",
    "Permute",
    "Activation",
    "GLU",
    "PReLU",
    "SwiGLU",
    "BatchNorm",
    "BatchNorm1D",
    "BatchNorm2D",
    "BatchNorm3D",
    "RMSNorm",
    "GroupNorm",
    "InstanceNorm",
    "Inputs",
    "Layer",
    "Operation",
    "Parameters",
    "Shape",
    "Conv2D",
    "Dense",
    "Add",
    "Multiply",
    "Select",
    "Concat",
    "Flatten",
    "Embedding",
    "LayerNorm",
]
