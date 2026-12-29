"""Synchronous predictive coding with explicit neighbor messages and local updates."""

import torch
from torch import nn

from ...layers.attention import multi_head_attention
from ...layers.torch_blocks import CausalSelfAttention, FeedForward
from ...operations.torch_activations import Activation
from ...operations.torch_activations import activation as activate
from .grouped import GroupState, ResidualGroup
from .local import (
    AttentionLayout,
    ConcatState,
    Conv2dState,
    EmbeddingState,
    FlattenState,
    GateState,
    Input,
    LinearState,
    MixState,
    NormState,
    ProbabilityState,
    SumState,
    rows,
)
from .local_transform import LocalTransform


def classification_signal(logits, labels):
    signal = -logits.softmax(-1)
    index = labels.unsqueeze(-1)
    return signal.scatter_add_(-1, index, torch.ones_like(index, dtype=logits.dtype))


@torch.no_grad()
def precision_ratios(weights, gains, *, coupling=0.05, readout_coupling=0.2):
    """Inverse precision ratios for callers supplying a linear chain."""
    costs = []
    for consumers, v in zip(weights, gains, strict=True):
        if isinstance(v, LocalTransform):
            inverse = v.inverse()
            effective = (inverse.apply(layer.weight, transpose=True) for layer in consumers)
        else:
            effective = (layer.weight / v for layer in consumers)
        costs.append(sum(w.square().sum() for w in effective))
    sizes = torch.stack(costs)
    budgets = sizes.new_full(sizes.shape, coupling)
    budgets[-1] = readout_coupling
    return budgets.square() / sizes.clamp_min(1.0)


class LocalGraph:
    """One forward initialization per batch. Each state is a derivative boundary."""

    def __init__(self):
        self.states = []

    def _add(self, state):
        self.states.append(state)
        return state

    @torch.no_grad()
    def embedding(self, ids, token, position=None, gain=None):
        return self._add(EmbeddingState(ids, token, position, gain))

    @torch.no_grad()
    def residual_group(self, group, value, norm=None, gain=None, *, residual_parent=None):
        """Optionally connect a preceding state through a direct unit skip."""
        if residual_parent is not None and residual_parent not in self.states:
            raise ValueError("Residual parent must belong to this graph")
        return self._add(GroupState(group, value, norm, gain, residual_parent))

    @torch.no_grad()
    def residual_branch(self, parent, module, *, gain=None, derivative="local_autograd"):
        """One residual state for parent + module(parent), using its local error."""
        if parent not in self.states:
            raise ValueError("Expected a residual parent in this graph")
        group = ResidualGroup(learning_rule="prediction_error", derivative=derivative)
        branch = group.predict(module, parent.initial)
        if branch.shape != parent.initial.shape:
            raise ValueError("Residual branch must preserve the input shape")
        return self.residual_group(
            group, parent.initial + branch, gain=gain, residual_parent=parent
        )

    @torch.no_grad()
    def linear(self, parent, layer, activation="linear", gain=None, dropout=None):
        if torch.is_tensor(parent):
            parent = Input((), parent)
        if type(layer) is not nn.Linear:
            raise TypeError("A local linear state requires a single nn.Linear")
        return self._add(LinearState(parent, layer, activation, gain, dropout))

    @torch.no_grad()
    def conv2d(self, parent, layer, activation="linear", gain=None, dropout=None):
        """Apply a single nn.Conv2d to a clamped NHWC input or another state."""
        if type(layer) is not nn.Conv2d:
            raise TypeError("A local convolution requires a single nn.Conv2d")
        if torch.is_tensor(parent):
            parent = Input((), parent)
        return self._add(Conv2dState(parent, layer, activation, gain, dropout))

    @torch.no_grad()
    def flatten(self, parent, gain=None):
        """Keep the batch axis and flatten all other dimensions."""
        return self._add(FlattenState(parent, gain))

    @torch.no_grad()
    def norm(self, parent, layer, gain=None):
        return self._add(NormState(parent, layer, gain))

    @torch.no_grad()
    def add(self, left, right, gain=None):
        return self._add(SumState(left, right, gain))

    @torch.no_grad()
    def gate(self, parent, name):
        return self._add(GateState(parent, name))

    @torch.no_grad()
    def concat(self, *parts):
        return self._add(ConcatState(*parts))

    @torch.no_grad()
    def attention(self, qkv, heads, *, rotary=None, reference=False, gain=None):
        shape = qkv.initial.shape
        if (
            len(shape) != 3
            or not isinstance(heads, int)
            or heads < 1
            or shape[-1] % (3 * heads)
        ):
            raise ValueError("Expected packed (batch, time, 3 * heads * head_dim) projections")
        layout = AttentionLayout(heads, rotary, reference)
        probs = self._add(ProbabilityState(qkv, layout))
        return self._add(MixState(probs, qkv, layout, gain))

    @torch.no_grad()
    def residual_mlp(
        self,
        parent,
        up,
        down,
        *,
        activation="gelu",
        norm=None,
        dropout=None,
        hidden_gain=None,
        gain=None,
        grouped=False,
        learning_rule="oja",
        derivative="analytical",
    ):
        """Separate stages by default. Grouped branches can learn from one error."""
        if parent not in self.states:
            raise ValueError("Expected a residual parent in this graph")
        width = parent.initial.size(-1)
        if (
            up.in_features != width
            or down.out_features != width
            or up.out_features != down.in_features
        ):
            raise ValueError("Incompatible residual MLP widths")
        if grouped:
            if hidden_gain is not None:
                raise ValueError("A hidden gain requires a separate hidden state")
            if learning_rule == "prediction_error":
                module = FeedForward(
                    up, down, activation=activation, norm=norm, dropout=dropout
                )
                return self.residual_branch(parent, module, gain=gain, derivative=derivative)
            group = ResidualGroup(learning_rule=learning_rule, derivative=derivative)
            x = parent.initial if norm is None else group.normalize(parent.initial, norm)
            h = activate(activation, group.project(x, up))
            if dropout is not None:
                h = dropout(h)
            value = group.write(parent.initial, h, down, dropout)
            return self.residual_group(group, value, gain=gain, residual_parent=parent)
        if learning_rule != "oja" or derivative != "analytical":
            raise ValueError("Group learning options require grouped=True")
        x = parent if norm is None else self.norm(parent, norm)
        h = self.linear(x, up, activation, gain=hidden_gain, dropout=dropout)
        branch = self.linear(h, down, dropout=dropout)
        return self.add(parent, branch, gain=gain)

    @torch.no_grad()
    def residual_attention(
        self,
        parent,
        qkv,
        out,
        heads,
        *,
        rotary=None,
        norm=None,
        dropout=None,
        context_gain=None,
        gain=None,
        grouped=False,
        learning_rule="oja",
        derivative="analytical",
    ):
        """Causal self-attention with a packed linear projection or three separate ones.

        Projection, probabilities, mixed values, output and sum all relax separately.
        The skip and attention paths contribute their own messages to the parent.
        Grouped inference sends feedback through the skip. Choose oja, frozen or
        prediction_error to determine how internal features learn after relaxation.
        """
        if parent not in self.states or parent.initial.ndim != 3:
            raise ValueError("Expected a sequence state in this graph")
        width = parent.initial.size(-1)
        packed = isinstance(qkv, nn.Linear)
        if packed:
            valid = qkv.in_features == width and qkv.out_features == 3 * out.in_features
        else:
            valid = len(qkv) == 3 and all(
                p.in_features == width and p.out_features == out.in_features for p in qkv
            )
        if not valid or out.out_features != width:
            raise ValueError("Incompatible residual attention projections")
        if not isinstance(heads, int) or heads < 1 or out.in_features % heads:
            raise ValueError("Attention width must be divisible by a positive head count")
        if grouped:
            if context_gain is not None:
                raise ValueError("A context gain requires a separate mixing state")
            if learning_rule == "prediction_error":
                module = CausalSelfAttention(
                    qkv, out, heads, rotary=rotary, norm=norm, dropout=dropout
                )
                return self.residual_branch(parent, module, gain=gain, derivative=derivative)
            group = ResidualGroup(learning_rule=learning_rule, derivative=derivative)
            x = parent.initial if norm is None else group.normalize(parent.initial, norm)
            if packed:
                q, k, v = group.project(x, qkv).chunk(3, -1)
            else:
                q, k, v = (group.project(x, p) for p in qkv)
            if rotary is not None:
                q, k = rotary(q), rotary(k)
            context = multi_head_attention(q, k, v, heads, causal=True)
            value = group.write(parent.initial, context, out, dropout)
            return self.residual_group(group, value, gain=gain, residual_parent=parent)
        if learning_rule != "oja" or derivative != "analytical":
            raise ValueError("Group learning options require grouped=True")
        x = parent if norm is None else self.norm(parent, norm)
        projected = (
            self.linear(x, qkv) if packed else self.concat(*(self.linear(x, p) for p in qkv))
        )
        context = self.attention(projected, heads, rotary=rotary, gain=context_gain)
        branch = self.linear(context, out, dropout=dropout)
        return self.add(parent, branch, gain=gain)

    def _precision(self, readout, coupling, beta):
        # Only scalar precisions travel in reverse topological order. Log-space
        # keeps adjacent ratios representable even for extremely deep chains.
        last = self.states[-1]
        if beta is None:
            w = last.coordinates(readout.weight, transpose=True)
            last.log_p = (w.square().sum().clamp_min(1e-12) / coupling**2).log().double()
            for parent in reversed(self.states[:-1]):
                if not parent.children:
                    raise ValueError("Every predictive state must connect to the readout")
                terms = []
                for child, port in parent.children:
                    size = child.cost(port)
                    if parent.gain is not None and not isinstance(child, LinearState):
                        size = size * parent.inverse_bound()
                    factor = size.clamp_min(1e-12) * len(child.parents) / coupling**2
                    terms.append(child.log_p + factor.log().double())
                parent.log_p = (
                    terms[0] if len(terms) == 1 else torch.logsumexp(torch.stack(terms), 0)
                )
        else:
            if len(beta) != len(self.states):
                raise ValueError("Need one precision ratio per state")
            logs = -beta.double().log().flip(0).cumsum(0).flip(0)
            for state, p in zip(self.states, logs.unbind(), strict=True):
                state.log_p = p
        for node in self.states:
            node.scale = (-node.log_p).exp().to(node.ref.dtype)
            node.ratios = [
                (node.log_p - p.log_p).exp().to(node.ref.dtype)
                for p in node.parents
                if not isinstance(p, Input)
            ]

    @torch.inference_mode()
    def solve(
        self,
        labels,
        readout,
        groups,
        *,
        cap=None,
        tolerance=1e-3,
        coupling=0.2,
        beta=None,
        fixed_rounds=None,
    ):
        if not self.states or type(readout) is not nn.Linear:
            raise ValueError("A local graph needs states and a linear readout")
        if hasattr(self.states[0], "scale"):
            raise RuntimeError("Build a fresh local graph for each batch")
        if fixed_rounds is not None:
            if type(fixed_rounds) is not int or fixed_rounds < 1 or cap is not None:
                raise ValueError("Use either positive fixed_rounds or an adaptive cap")
            cap = fixed_rounds
        if cap is None:
            cap = max(30, 2 * len(self.states))
        if cap < 0 or tolerance < 0 or coupling <= 0:
            raise ValueError("Invalid relaxation settings")
        self._precision(readout, coupling, beta)
        last = self.states[-1]
        if labels.shape != last.ref.shape[:-1]:
            raise ValueError("Expected one integer target per prediction")
        # All hidden errors vanish at initialization. Only the classifier can
        # send a message in round zero. Reuse unchanged messages across rounds.
        changed = []
        cached = {node: last.ref.new_zeros(()) for node in self.states}
        for rounds in range(cap + 1):
            refresh = {child for p in changed for child, _ in p.children}
            dirty = set(changed) | refresh
            pending = set(dirty)
            for node in refresh:
                node.refresh(
                    *(
                        ratio * p.displacement()
                        for ratio, p in zip(node.ratios, node.parents, strict=True)
                    )
                )
            for node in dirty:
                node.error = node.q - node.change
                if node.parents:
                    node.feedback()
                    pending.update(p for p in node.parents if not isinstance(p, Input))
            if rounds == 0 or last in dirty:
                task = classification_signal(readout(last.value), labels)
                output_message = task @ readout.weight
                pending.add(last)
            proposals = []
            residuals = []
            for node in self.states:
                if node not in pending:
                    continue
                message = (
                    output_message
                    if node is last
                    else sum(child.messages[port] for child, port in node.children)
                )
                if node.gain is not None:
                    message = node.coordinates(message, transpose=True)
                proposal = node.change + message
                proposals.append((node, proposal))
                cached[node] = (proposal - node.q).norm() / node.q.norm().clamp_min(1e-10)
                residuals.append(cached[node])
            residual = torch.stack(residuals)
            # No accepted state becomes visible until all proposals were computed.
            if rounds == cap:
                break
            if fixed_rounds is None:
                active = (residual > tolerance).tolist()
                if not any(active):
                    break
            else:
                # Commit exactly the requested number of synchronous rounds.
                # The final evaluation measures the remaining residual only.
                active = [True] * len(proposals)
            changed = []
            for (node, proposal), accept in zip(proposals, active, strict=True):
                if accept:
                    node.commit(proposal)
                    changed.append(node)

        # One local correlation per parameter use. Shared weights accumulate
        # contributions, with all states and parameters held fixed throughout.
        n = labels.numel()
        totals = {}
        gain_grads = []
        transforms = {}
        for node in self.states:
            if isinstance(node.gain, LocalTransform):
                v = node.gain
                grad = v.gradients(rows(node.value), rows(node.error), n)
                if v in transforms:
                    grad = tuple(a + b for a, b in zip(transforms[v], grad, strict=True))
                transforms[v] = grad
            elif node.gain is not None:
                gain_grads.append((node.gain, rows(node.value * node.error).mean(0)))
            for p, direction in node.learn():
                totals[p] = totals[p] + direction if p in totals else direction
        totals[readout.weight] = totals.get(readout.weight, 0) + rows(task).T @ rows(last.value)
        if readout.bias is not None:
            totals[readout.bias] = totals.get(readout.bias, 0) + rows(task).sum(0)
        directions = [
            tuple(totals[p] / n if p in totals else torch.zeros_like(p) for p in group)
            for group in groups
        ]
        gain_grads.extend(transforms.items())
        return directions, gain_grads, rounds, torch.stack(list(cached.values())).max()


def _affine(predictor):
    if type(predictor) is nn.Linear:
        return predictor, "linear"
    if (
        type(predictor) is nn.Sequential
        and len(predictor) == 2
        and type(predictor[0]) is nn.Linear
        and isinstance(predictor[1], Activation)
    ):
        return predictor[0], predictor[1].name
    raise TypeError(
        "Opaque predictors are unsupported. Give each operation a LocalGraph state."
    )


@torch.inference_mode()
def chain_directions(x, y, *, predictors, gains, readout, groups, beta, cap=30, tolerance=1e-3):
    graph = LocalGraph()
    state = x
    for predictor, v in zip(predictors, gains, strict=True):
        layer, name = _affine(predictor)
        state = graph.linear(state, layer, name, gain=v)
    return graph.solve(y, readout, groups, beta=beta, cap=cap, tolerance=tolerance)


@torch.inference_mode()
def relu_head_directions(
    x, y, *, encoder, encoder_params, hidden, readout, gains, cap=30, tolerance=1e-3
):
    """Two explicit affine predictors. An opaque encoder cannot run here."""
    layer, name = _affine(encoder)
    graph = LocalGraph()
    first = graph.linear(x, layer, name, gain=gains[0])
    graph.linear(first, hidden, "relu", gain=gains[1])
    groups = [encoder_params, hidden.parameters(), readout.parameters()]
    return graph.solve(y, readout, groups, cap=cap, tolerance=tolerance)
