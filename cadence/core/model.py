"""Public Cadence model. Prediction never changes trainable parameters."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike

from ..layers.base import BoundLayer
from ..mechanisms.consolidation import fold
from ..mechanisms.growth import widen
from ..mechanisms.transfer import interfaces, transfer
from ..operations.activations import Activation
from ..optimizers import Optimizer
from .config import (
    ConsolidationConfig,
    InferenceConfig,
    Layer,
    LearningConfig,
    PredictionMode,
    TransferConfig,
    check_count,
    check_fraction,
)
from .graph import Node, compile_graph
from .inference import Inference, relax
from .learning import update_task
from .losses import Loss
from .numpy import Array, Operation, Shape, batch

if TYPE_CHECKING:
    import torch

_LEARNING = LearningConfig()
_TRANSFER = TransferConfig()
_CONSOLIDATION = ConsolidationConfig()
_INFERENCE = InferenceConfig()
LearningPhase = Literal["training", "post_training"]
Batch = ArrayLike | Mapping[str, ArrayLike]


class Cadence:
    """A predictive coding graph. A sequential layer list is shorthand for a chain."""

    def __init__(
        self,
        input_dim: int | Shape | None = None,
        layers: Sequence[Layer | Operation] | None = None,
        *,
        inputs: Mapping[str, int | Shape] | None = None,
        nodes: Mapping[str, Node] | None = None,
        learning: LearningConfig = _LEARNING,
        optimizer: Optimizer | None = None,
        loss: str | Loss | Mapping[str, str | Loss] = "mse",
        transfer: TransferConfig = _TRANSFER,
        consolidation: ConsolidationConfig = _CONSOLIDATION,
        training: InferenceConfig = _INFERENCE,
        post_training: InferenceConfig | None = None,
        prediction: InferenceConfig = _INFERENCE,
        prediction_mode: PredictionMode = "multi_pass",
        backend: Literal["numpy", "torch"] | None = None,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
        cuda_graphs: bool = False,
        seed: int | None = None,
    ):
        if inputs is None and nodes is None:
            if input_dim is None or not layers:
                raise ValueError("Provide input_dim and one or more layers")
            inputs = {"input": input_dim}
            nodes = {}
            previous = "input"
            for i, spec in enumerate(layers):
                name = f"layer_{i}"
                nodes[name] = Node(spec, previous)
                previous = name
        elif inputs is None or nodes is None or input_dim is not None or layers is not None:
            raise ValueError("Use either input_dim and layers or inputs and nodes")
        if prediction_mode not in ("one_pass", "multi_pass"):
            raise ValueError("Unknown prediction mode")
        self._default_rates = (learning.w_lr, learning.v_lr)
        self._optimizer = None
        self.training = training
        # Preserve the previous transfer_batch defaults for existing models.
        self.post_training = replace(prediction) if post_training is None else post_training
        self.prediction = prediction
        self.prediction_mode = prediction_mode
        self.consolidation = consolidation
        self.batches_trained = 0
        self.backend = ("numpy" if device is None else "torch") if backend is None else backend
        self._torch = None
        if self.backend == "torch":
            from .torch import _torch

            _torch()  # Raise the usual optional dependency error before loading the backend.
            from .torch_backend.backend import TorchBackend

            self._torch = TorchBackend(device or "cpu", dtype or "float32", cuda_graphs)
            self.device, self.dtype = self._torch.device, self._torch.dtype
        elif self.backend == "numpy":
            if cuda_graphs:
                raise ValueError("CUDA graphs require the torch CUDA backend")
            if device not in (None, "cpu") or dtype not in (None, "float64"):
                raise ValueError(
                    "NumPy uses CPU float64. Use backend='torch' for other options."
                )
            self.device, self.dtype = "cpu", "float64"
        else:
            raise ValueError("backend must be numpy or torch")
        # Structural and diagnostic choices must not shift the training streams.
        streams = np.random.SeedSequence(seed).spawn(7)
        (
            rng,
            factors,
            self._train_rng,
            self._predict_rng,
            self._shuffle_rng,
            self._post_rng,
            self._post_shuffle_rng,
        ) = (np.random.default_rng(stream) for stream in streams)
        self.plan, self.layers = compile_graph(inputs, nodes, learning, transfer, rng, factors)
        if self._torch:
            self.layers = self._torch.bind(self.layers)
        if optimizer is not None:
            self.optimizer = optimizer
        heads = {self.plan.names[j] for j in self.plan.outputs}
        choices = dict(loss) if isinstance(loss, Mapping) else dict.fromkeys(heads, loss)
        if not choices.keys() <= heads:
            raise ValueError("Losses can only be configured on output nodes")
        self.losses = {}
        for name, value in choices.items():
            objective = value if isinstance(value, Loss) else Loss(value)
            head = self.nodes[name]
            activation = (
                head.operation.name
                if isinstance(head.operation, Activation)
                else head.activation
            )
            if objective.logits and activation != "linear":
                raise ValueError("Classification losses expect linear logits")
            self.losses[name] = objective

    @property
    def optimizer(self) -> Optimizer | None:
        """Native optimizer for train_batch and fit. Reassignment resets its history."""
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer: Optimizer | None) -> None:
        if optimizer is not None and not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be a Cadence optimizer")
        w_lr, v_lr = self._default_rates
        if optimizer is not None:
            w_lr = optimizer.lr
            v_lr = w_lr if optimizer.v_lr is None else optimizer.v_lr
        for group in self.plan.groups:
            layer = self.layers[group[0]]
            if layer.spec.learning is None:
                layer.learning = replace(layer.learning, w_lr=w_lr, v_lr=v_lr)
            layer.optimizer_state = {}
        self._optimizer = optimizer

    @property
    def nodes(self) -> dict[str, BoundLayer]:
        return dict(zip(self.plan.names[self.plan.inputs :], self.layers, strict=True))

    @property
    def shapes(self) -> dict[str, Shape]:
        return dict(zip(self.plan.names, self.plan.shapes, strict=True))

    @property
    def transferable_indices(self) -> tuple[int, ...]:
        """Latent sources with an exact transfer and consolidation rule."""
        return tuple(interfaces(self.plan, self.layers))

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(s[-1] for s in self.plan.shapes)

    @property
    def parameter_count(self) -> int:
        return sum(self.layers[group[0]].parameter_count for group in self.plan.groups)

    def parameters(self) -> tuple[torch.Tensor, ...]:
        """Return task and unfactorized latent tensors once per shared group."""
        self._check_external_learning()
        params = []
        for group in self.plan.groups:
            layer = self.layers[group[0]]
            params.extend(layer.params.values())
            if layer.latent is not None:
                params.extend(layer.latent.parameters)
        return tuple(params)

    def _check_external_learning(self) -> None:
        if self._torch is None:
            raise ValueError("External optimizers require the torch backend")
        if any(layer.spec.rank is not None for layer in self.layers):
            raise ValueError("External optimizers require unfactorized latent maps")

    def project_latents(self) -> None:
        """Enforce each V radius in place after an external optimizer step."""
        self._check_external_learning()
        for group in self.plan.groups:
            latent = self.layers[group[0]].latent
            if latent is not None:
                latent.project_in_place()

    def finish_optimizer_step(self, trace: Inference) -> None:
        """After optimizer.step(), project V, transfer and run any scheduled fold.

        Pass the trace from this batch's local_backward. The optimizer keeps its
        parameter references and running moments across both transformations.
        """
        if trace.plan is not self.plan:
            raise ValueError("Use a trace from this model and its current graph")
        self.project_latents()
        if self._fold_due() or any(layer.transfer.enabled for layer in self.layers):
            with self._transaction() as staged:
                self._apply_mechanisms(staged, trace.states)
        self.batches_trained += 1

    def local_backward(
        self,
        x: Batch,
        target: Batch,
        *,
        config: InferenceConfig | None = None,
        seed: int | None = None,
    ) -> Inference:
        """Relax once and accumulate mean local gradients for an external torch optimizer.

        Call optimizer.zero_grad() before this method and optimizer.step() afterwards.
        Then call finish_optimizer_step(trace) for projection, transfer and consolidation.
        Gradients alone do not advance the batch counter. As in train_batch, training
        operations can update their running statistics.
        """
        self._check_external_learning()
        if target is None:
            raise ValueError("Training requires targets")
        result, bound = self._infer(x, target, "training", config, seed)
        self._torch.local_backward(self, bound, result)
        return result

    def _data(self, x: Batch, target: Batch | None = None) -> dict[int, Array]:
        plan = self.plan
        names = plan.names[: plan.inputs]
        if not isinstance(x, Mapping):
            if len(names) != 1:
                raise ValueError("Multiple inputs require a mapping by name")
            x = {names[0]: x}
        if set(x) != set(names):
            raise ValueError(f"Expected inputs {names}")
        values = dict(x)
        if target is not None:
            if not isinstance(target, Mapping):
                if len(plan.outputs) != 1:
                    raise ValueError("Multiple outputs require named targets")
                target = {plan.names[plan.outputs[0]]: target}
            if not target or not set(target).issubset(plan.names[plan.inputs :]):
                raise ValueError("Clamp at least one known prediction node")
            for name, y in target.items():
                objective = self.losses.get(name)
                if self._torch:
                    values[name] = self._torch.targets(objective, y, self.shapes[name])
                else:
                    values[name] = objective.targets(y, self.shapes[name]) if objective else y
        convert = self._torch.batch if self._torch else batch
        fixed = {
            j: convert(values[name], plan.shapes[j], name)
            for j, name in enumerate(plan.names)
            if name in values
        }
        if any(len(v) != len(fixed[0]) for v in fixed.values()):
            raise ValueError("Inputs and targets need equal batch sizes")
        return fixed

    def infer(
        self,
        x: Batch,
        target: Batch | None = None,
        *,
        phase: LearningPhase | Literal["prediction"] | None = None,
        config: InferenceConfig | None = None,
        seed: int | None = None,
    ) -> Inference:
        """Return the state trajectory diagnostics without learning.

        A single target clamps the sole output. A mapping clamps named predictions.
        By default a target selects training, otherwise prediction.
        """
        result, _ = self._infer(x, target, phase, config, seed)
        return result

    def _infer(self, x, target, phase, config, seed):
        fixed = self._data(x, target)
        if phase is None:
            phase = "prediction" if target is None else "training"
        if phase == "post_training":
            cfg, rng = self.post_training, self._post_rng
        elif phase == "training" and target is not None:
            cfg, rng = self.training, self._train_rng
        elif phase == "prediction" and target is None:
            cfg, rng = self.prediction, self._predict_rng
        else:
            raise ValueError("Use training with targets, prediction without, or post_training")
        if seed is not None:
            rng = np.random.default_rng(seed)
        if self._torch:
            return self._torch.infer(self, fixed, config or cfg, rng)
        layers = self.layers
        if target is not None:
            # Never install masks or live batch statistics on an evaluation layer.
            layers = tuple(copy(layer) for layer in self.layers)
            for j, layer in enumerate(layers, self.plan.inputs):
                layer.operation = layer.operation.for_batch(layer.shape, len(fixed[0]), rng)
                loss = self.losses.get(self.plan.names[j])
                if j in fixed and loss is not None and loss.name != "mse":
                    layer.loss = loss
            for group in self.plan.groups:
                if len(group) > 1:
                    if len({layers[i].loss for i in group}) > 1:
                        raise ValueError("Tied nodes must use the same local loss")
                    if any(layers[i].operation is not self.layers[i].operation for i in group):
                        raise ValueError(
                            "Batch-dependent operations cannot share training state"
                        )
        return relax(self.plan, layers, fixed, config or cfg, rng), layers

    def predict(
        self,
        x: Batch,
        *,
        mode: PredictionMode | None = None,
        config: InferenceConfig | None = None,
        seed: int | None = None,
    ) -> Array | dict[str, Array]:
        """Return raw scores from a forward pass or free-output relaxation."""
        mode = self.prediction_mode if mode is None else mode
        if mode == "multi_pass":
            return self.infer(x, config=config, seed=seed).output
        if mode != "one_pass":
            raise ValueError("mode must be 'one_pass' or 'multi_pass'")
        return self._forward(x, solve=False)

    def _forward(self, x: Batch, *, solve: bool) -> Array | dict[str, Array]:
        states = list(self._data(x).values())
        for i, layer in enumerate(self.layers):
            h = layer.forward(*self.plan.arguments(states, i))
            states.append(layer.equilibrium(h) if solve else h)
        return self.plan.readout(states)

    def equilibrium(self, x: Batch) -> Array | dict[str, Array]:
        """Reference direct solution for checking multi-pass convergence."""
        return self._forward(x, solve=True)

    @contextmanager
    def _transaction(self) -> Iterator[list[BoundLayer]]:
        # Candidate operations replace arrays, never mutate the sources. Commit
        # to existing layer objects only when every layer and pair succeeded.
        staged = list(self.layers)
        for group in self.plan.groups:
            layer = copy(self.layers[group[0]])
            layer.params = layer.params.copy()
            layer.stats = copy(layer.stats)
            for i in group:
                staged[i] = layer
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            yield staged
        for group in self.plan.groups:
            i = group[0]
            self.layers[i].install(staged[i])

    def train_batch(
        self,
        x: Batch,
        target: Batch,
        *,
        phase: LearningPhase = "training",
        config: InferenceConfig | None = None,
        seed: int | None = None,
    ) -> Inference:
        """Clamp, relax, update locally, transfer, then honor the fold schedule."""
        if target is None:
            raise ValueError("Training requires targets")
        result, bound = self._infer(x, target, phase, config, seed)
        with self._transaction() as staged:
            if self._torch:
                self._torch.learn(self, staged, bound, result)
            else:
                for group in self.plan.groups:
                    i = group[0]
                    layer = staged[i]
                    layer.operation = bound[i].operation
                    layer.loss = bound[i].loss
                    update_task(layer, result, group, self.optimizer)
                    layer.operation = self.layers[i].operation.after_batch(
                        self.plan.arguments(result.states, i)
                    )
            self._apply_mechanisms(staged, result.states)
        self.batches_trained += 1
        return result

    def _fold_due(self) -> bool:
        every = self.consolidation.every
        return every is not None and (self.batches_trained + 1) % every == 0

    def _apply_mechanisms(self, staged, states):
        self._transfer(staged, states)
        if self._fold_due():
            schedule = self.consolidation
            self._fold(
                staged, schedule.fraction, self.transferable_indices, adaptive=schedule.adaptive
            )

    def fit(
        self,
        x: Batch,
        target: Batch,
        *,
        epochs: int = 1,
        batch_size: int = 64,
        shuffle: bool = True,
        phase: LearningPhase = "training",
    ) -> list[float]:
        """Use training or post_training inference for supervised epochs."""
        check_count("epochs", epochs)
        check_count("batch_size", batch_size)
        if target is None:
            raise ValueError("Training requires targets")
        fixed = self._data(x, target)
        n = len(fixed[0])
        rng = self._post_shuffle_rng if phase == "post_training" else self._shuffle_rng
        history = []
        for _ in range(epochs):
            if self._torch:
                order = self._torch.order(n, shuffle, rng)
            else:
                order = rng.permutation(n) if shuffle else np.arange(n)
            total = 0.0
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                inputs, targets = {}, {}
                for j, value in fixed.items():
                    dest = inputs if j < self.plan.inputs else targets
                    dest[self.plan.names[j]] = value[idx]
                result = self.train_batch(inputs, targets, phase=phase)
                total += result.energy[-1] * len(idx)
            history.append(float(total / n))
        return history

    def transfer_batch(
        self, x: Batch, *, config: InferenceConfig | None = None, seed: int | None = None
    ) -> Inference:
        """Relax with post-training settings and transfer without labels."""
        result = self.infer(x, phase="post_training", config=config, seed=seed)
        with self._transaction() as staged:
            self._transfer(staged, result.states)
        return result

    def _transfer(self, staged, states):
        apply = self._torch.transfer if self._torch else transfer
        apply(self.plan, staged, states)

    def _fold(self, staged, fraction, indices, *, adaptive=False):
        apply = self._torch.fold if self._torch else fold
        apply(self.plan, staged, fraction, indices, adaptive=adaptive)

    def consolidate(
        self, fraction: float = 1.0, *, indices: Sequence[int] | None = None
    ) -> None:
        """Fold a fraction of each selected V into W. Indices are zero-based."""
        check_fraction("fraction", fraction)
        if indices is None:
            indices = range(len(self.layers))
        for i in indices:
            check_count("index", i, 0)
            if i >= len(self.layers):
                raise IndexError("Layer index out of range")
        with self._transaction() as staged:
            self._fold(staged, fraction, indices)

    def grow(self, index: int, width: int) -> None:
        """Widen widths[index] between batches. Zero selects input features."""
        grow = self._torch.widen if self._torch else widen
        self.plan = grow(self.plan, self.layers, index, width, self._train_rng)
        # Widening can repack V's blocks as well as changing the dense shapes.
        for layer in self.layers[max(0, index - 1) : index + 1]:
            layer.optimizer_state = {}
