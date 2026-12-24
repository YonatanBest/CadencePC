"""Built-in trainable layers and parameter bindings."""

from ..core.config import Layer
from ..core.numpy import Operation, rows
from .attention import CrossAttention, SelfAttention
from .base import BoundLayer, Diagnostics
from .convolution import (
    Conv1D,
    Conv2D,
    Conv3D,
    ConvTranspose1D,
    ConvTranspose2D,
    ConvTranspose3D,
    DepthwiseConv2D,
    SeparableConv2D,
)
from .dense import Dense
from .dropout import Dropout, DropPath, SpatialDropout
from .lstm import LSTM
from .pooling import (
    AdaptiveAvgPool1D,
    AdaptiveAvgPool2D,
    AdaptiveAvgPool3D,
    AdaptiveMaxPool1D,
    AdaptiveMaxPool2D,
    AdaptiveMaxPool3D,
    AvgPool1D,
    AvgPool2D,
    AvgPool3D,
    GlobalAvgPool1D,
    GlobalAvgPool2D,
    GlobalAvgPool3D,
    GlobalMaxPool1D,
    GlobalMaxPool2D,
    GlobalMaxPool3D,
    MaxPool1D,
    MaxPool2D,
    MaxPool3D,
)
from .recurrent import RNN
from .regularization import SpectralNorm, WeightNorm
from .spiking import LIF
from .transformer import TransformerBlock
from .upsampling import Upsample1D, Upsample2D, Upsample3D

__all__ = [
    "CrossAttention",
    "Conv1D",
    "Conv3D",
    "ConvTranspose1D",
    "ConvTranspose2D",
    "ConvTranspose3D",
    "DepthwiseConv2D",
    "SeparableConv2D",
    "MaxPool1D",
    "MaxPool3D",
    "AvgPool1D",
    "AvgPool2D",
    "AvgPool3D",
    "AdaptiveMaxPool1D",
    "AdaptiveMaxPool2D",
    "AdaptiveMaxPool3D",
    "AdaptiveAvgPool1D",
    "AdaptiveAvgPool2D",
    "AdaptiveAvgPool3D",
    "GlobalMaxPool1D",
    "GlobalMaxPool2D",
    "GlobalMaxPool3D",
    "GlobalAvgPool1D",
    "GlobalAvgPool2D",
    "GlobalAvgPool3D",
    "Dropout",
    "DropPath",
    "SpatialDropout",
    "Upsample1D",
    "Upsample2D",
    "Upsample3D",
    "WeightNorm",
    "SpectralNorm",
    "BoundLayer",
    "Layer",
    "rows",
    "Diagnostics",
    "Dense",
    "Conv2D",
    "Operation",
    "MaxPool2D",
    "RNN",
    "LSTM",
    "SelfAttention",
    "TransformerBlock",
    "LIF",
]
