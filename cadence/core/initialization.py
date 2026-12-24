"""Initializers for feature-last linear maps and convolution kernels."""

import numpy as np

INITIALIZERS = frozenset(
    {
        "xavier_uniform",
        "xavier_normal",
        "he_uniform",
        "he_normal",
        "lecun_uniform",
        "lecun_normal",
        "orthogonal",
        "zeros",
        "ones",
        "normal",
        "uniform",
    }
)


def initialize(rng, shape, method="xavier_uniform", *, fan_in=None, fan_out=None):
    """Use explicit convolution fans when the storage layout differs from a matrix."""
    if method not in INITIALIZERS:
        raise ValueError(f"Unknown initializer {method!r}")
    if method in ("zeros", "ones"):
        return np.full(shape, float(method == "ones"))
    if method == "normal":
        return rng.normal(0, 0.02, shape)
    if method == "uniform":
        return rng.uniform(-0.05, 0.05, shape)
    if method == "orthogonal":
        m, n = int(np.prod(shape[:-1])), shape[-1]
        q, r = np.linalg.qr(rng.normal(size=(max(m, n), min(m, n))))
        q *= np.where(np.diag(r) < 0, -1.0, 1.0)
        return (q.T if m < n else q).reshape(shape)
    fan_in = fan_in or int(np.prod(shape[:-1]))
    fan_out = fan_out or shape[-1] * int(np.prod(shape[:-2]))
    family, distribution = method.split("_")
    variance = {"he": 2 / fan_in, "lecun": 1 / fan_in, "xavier": 2 / (fan_in + fan_out)}[family]
    if distribution == "normal":
        return rng.normal(0, np.sqrt(variance), shape)
    limit = np.sqrt(3 * variance)
    return rng.uniform(-limit, limit, shape)
