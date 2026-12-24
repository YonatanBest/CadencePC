"""Optional PyTorch operations. Only a single node participates in autograd."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

from .config import Layer
from .numpy import Operation


def _torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise ImportError(
            'Install optional PyTorch support with pip install -e ".[torch]"'
        ) from exc
    return torch


@dataclass(frozen=True, kw_only=True)
class TorchOperation(Operation):
    """Define compute with Torch tensors. The model backend owns states and parameters.

    Each derivative is recomputed at the current local inputs. No autograd graph
    is retained between relaxation steps, nodes, or learning trials.
    """

    device: str = "cpu"
    spec: Layer | None = None

    @abstractmethod
    def compute(self, inputs, params):
        """Evaluate the raw prediction with PyTorch, without mutating arguments."""

    def _tensor(self, value):
        torch = _torch()
        if any(stride < 0 for stride in value.strides):
            value = value.copy()
        return torch.as_tensor(value, dtype=torch.float64, device=self.device)

    def _arguments(self, inputs, params):
        xs = tuple(self._tensor(x) for x in inputs)
        ps = {key: self._tensor(p) for key, p in params.items()}
        return xs, ps

    def forward(self, inputs, params):
        with _torch().no_grad():
            return self.compute(*self._arguments(inputs, params)).detach().cpu().numpy()

    def _products(self, inputs, params, delta, *, parameters):
        torch = _torch()
        with torch.enable_grad():
            xs, ps = self._arguments(inputs, params)
            args = tuple(ps.values()) if parameters else xs
            for arg in args:
                arg.requires_grad_()
            y = self.compute(xs, ps)
            grads = torch.autograd.grad(y, args, grad_outputs=self._tensor(delta))
        return tuple(g.detach().cpu().numpy() for g in grads)

    def feedback(self, inputs, params, delta):
        return self._products(inputs, params, delta, parameters=False)

    def parameter_gradients(self, inputs, params, delta):
        if not params:
            return {}
        values = self._products(inputs, params, delta, parameters=True)
        return dict(zip(params, values, strict=True))

    def parameter_response(self, inputs, params, direction):
        xs, ps = self._arguments(inputs, params)
        tangent = tuple(self._tensor(direction[key]) for key in ps)

        def predict(*values):
            return self.compute(xs, dict(zip(ps, values, strict=True)))

        _, response = _torch().autograd.functional.jvp(predict, tuple(ps.values()), tangent)
        return response.detach().cpu().numpy()
