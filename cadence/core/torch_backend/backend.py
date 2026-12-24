"""Configure and run tensor operations for a PyTorch-backed Cadence model."""

from copy import copy

import numpy as np
import torch

from ..numpy import rows
from .inference import readout, relax
from .latent import fold, transfer, widen
from .learning import update
from .operations import TorchLayer
from .replay import Replay


class TorchBackend:
    transfer = staticmethod(transfer)
    fold = staticmethod(fold)
    widen = staticmethod(widen)

    def __init__(self, device, dtype, cuda_graphs=False):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Choose a CPU or CUDA device")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA unavailable. Select a CUDA-enabled PyTorch installation or use device='cpu'."
                )
            index = (
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            )
            if index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {index} does not exist")
            self.device = torch.device("cuda", index)
        if dtype not in ("float32", "float64", torch.float32, torch.float64):
            raise ValueError("Specify float32 or float64")
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.options = dict(device=self.device, dtype=self.dtype)
        if cuda_graphs and self.device.type != "cuda":
            raise ValueError("CUDA graphs require a CUDA device")
        self.replays = {} if cuda_graphs else None

    def __deepcopy__(self, memo):
        # Checkpoints must never share a captured graph or its input buffers.
        return type(self)(self.device, self.dtype, self.replays is not None)

    def tensor(self, x):
        if isinstance(x, np.ndarray) and (
            not x.flags.writeable or any(s < 0 for s in x.strides)
        ):
            x = x.copy()
        return torch.as_tensor(x, **self.options).detach()

    def bind(self, layers):
        bound = {}
        for layer in layers:
            if layer not in bound:
                bound[layer] = TorchLayer(layer, self)
        return tuple(bound[layer] for layer in layers)

    def batch(self, x, shape, name):
        a = self.tensor(x)
        if a.shape[1:] != shape or not len(a):
            raise ValueError(f"{name} must have a nonempty batch followed by shape {shape}")
        if not torch.isfinite(a).all():
            raise ValueError(f"{name} must be finite")
        return a.clone()

    def targets(self, loss, value, shape):
        if loss is None:
            return value
        y = self.tensor(value)
        if y.ndim == len(shape) and y.shape[1:] == shape[:-1]:
            if loss.name == "cross_entropy":
                if not ((y >= 0) & (y < shape[-1]) & (y == y.floor())).all():
                    raise ValueError("Class indices must be integers within the output width")
                return y.new_zeros((*y.shape, shape[-1])).scatter_(
                    -1, y.long().unsqueeze(-1), 1.0
                )
            if shape[-1] == 1:
                y = y.unsqueeze(-1)
        if loss.logits:
            if y.shape[1:] != shape or not ((y >= 0) & (y <= 1)).all():
                raise ValueError("Expected target probabilities with the output shape")
            if (
                loss.name != "binary_cross_entropy"
                and not torch.isclose(y.sum(-1), y.new_ones(())).all()
            ):
                raise ValueError("Class probabilities must sum to one")
        return y

    def generator(self, rng):
        return torch.Generator(device=self.device).manual_seed(int(rng.integers(2**63 - 1)))

    def order(self, n, shuffle, rng):
        if shuffle:
            return torch.randperm(n, device=self.device, generator=self.generator(rng))
        return torch.arange(n, device=self.device)

    @torch.inference_mode(False)
    @torch.no_grad()
    def infer(self, model, fixed, cfg, rng):
        # Local derivatives need ordinary tensors even if the caller used
        # torch.inference_mode() around prediction.
        if any(value.is_inference() for value in fixed.values()):
            fixed = {i: value.clone() for i, value in fixed.items()}
        plan = model.plan
        layers = model.layers
        generator = self.generator(rng)
        if len(fixed) > plan.inputs:
            layers = tuple(copy(layer) for layer in layers)
            for j, layer in enumerate(layers, plan.inputs):
                layer.operation = layer.training_operation(
                    len(fixed[0]), generator, self.options
                )
                loss = model.losses.get(plan.names[j])
                if j in fixed and loss is not None and loss.name != "mse":
                    layer.loss = loss
            for group in plan.groups:
                if len(group) > 1:
                    if len({layers[i].loss for i in group}) > 1:
                        raise ValueError("Tied nodes must use the same local loss")
                    if any(layers[i].operation is not model.layers[i].operation for i in group):
                        raise ValueError(
                            "Batch-dependent operations cannot share training state"
                        )
            if self.replays is not None and Replay.supports(layers, cfg):
                key = (
                    plan.shapes,
                    tuple(fixed),
                    len(fixed[0]),
                    cfg,
                    tuple(x.loss for x in layers),
                )
                if key not in self.replays:
                    if len(self.replays) >= 8:
                        self.replays.pop(next(iter(self.replays)))
                    self.replays[key] = Replay(plan, layers, fixed, cfg, self.options)
                return self.replays[key](layers, fixed), layers
        return relax(plan, layers, fixed, cfg, generator, self.options), layers

    @torch.no_grad()
    def local_backward(self, model, bound, result):
        # Cadence deltas point downhill. PyTorch optimizers expect derivatives
        # of the objective, averaged over examples and summed over tied uses.
        n = len(result.states[0])

        def accumulate(p, grad):
            if p.grad is None:
                p.grad = grad
            else:
                p.grad.add_(grad)

        for i, layer in enumerate(bound):
            inputs = result.plan.arguments(result.states, i)
            directions = layer.parameter_gradients(inputs, result.deltas[i])
            for name, direction in directions.items():
                accumulate(layer.params[name], direction / -n)
            if layer.latent is not None:
                source = result.states[result.plan.inputs + i]
                drive = result.errors[i]
                if layer.loss is not None:
                    # A supervised readout is H V^-1. Use its scores and the
                    # loss drive through that solve, rather than the label state.
                    _, drive, source = readout(
                        layer.loss, layer.forward(*inputs), source, layer.latent
                    )
                grad = layer.latent.correction_gradient(rows(source), rows(drive), n)
                accumulate(layer.latent.parameters[0], grad)
            model.layers[i].operation = model.layers[i].after_batch(inputs)

    @torch.no_grad()
    def learn(self, model, staged, bound, result):
        for group in model.plan.groups:
            i = group[0]
            layer = staged[i]
            layer.operation = bound[i].operation
            layer.loss = bound[i].loss
            update(layer, result, group, model.optimizer)
            layer.operation = model.layers[i].after_batch(
                model.plan.arguments(result.states, i)
            )
