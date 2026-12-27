"""Synchronous predictive coding with explicit neighbor messages and local updates."""

import torch
from torch import nn

from ...operations.torch_activations import Activation
from .grouped import GroupState
from .local import (
    AttentionLayout,
    ConcatState,
    EmbeddingState,
    GateState,
    Input,
    LinearState,
    MixState,
    NormState,
    ProbabilityState,
    SumState,
    rows,
)


def classification_signal(logits, labels):
    signal = -logits.softmax(-1)
    index = labels.unsqueeze(-1)
    return signal.scatter_add_(-1, index, torch.ones_like(index, dtype=logits.dtype))


@torch.no_grad()
def precision_ratios(weights, gains, *, coupling=0.05, readout_coupling=0.2):
    """Inverse precision ratios for callers supplying a linear chain."""
    sizes = torch.stack(
        [
            sum((layer.weight / v).square().sum() for layer in consumers)
            for consumers, v in zip(weights, gains, strict=True)
        ]
    )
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
    def embedding(self, ids, token, position, gain=None):
        return self._add(EmbeddingState(ids, token, position, gain))

    @torch.no_grad()
    def residual_group(self, group, value, norm=None, gain=None, *, residual_parent=None):
        """Optionally connect a preceding state through a direct unit skip."""
        if residual_parent is not None and residual_parent not in self.states:
            raise ValueError("Residual parent must belong to this graph")
        return self._add(GroupState(group, value, norm, gain, residual_parent))

    @torch.no_grad()
    def linear(self, parent, layer, activation="linear", gain=None, dropout=None):
        if torch.is_tensor(parent):
            parent = Input((), parent)
        if type(layer) is not nn.Linear:
            raise TypeError("A local linear state requires a single nn.Linear")
        return self._add(LinearState(parent, layer, activation, gain, dropout))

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
        layout = AttentionLayout(heads, rotary, reference)
        probs = self._add(ProbabilityState(qkv, layout))
        return self._add(MixState(probs, qkv, layout, gain))

    def _precision(self, readout, coupling, beta):
        # Only scalar precisions travel in reverse topological order. Log-space
        # keeps adjacent ratios representable even for extremely deep chains.
        last = self.states[-1]
        if beta is None:
            w = readout.weight
            if last.gain is not None:
                w = w / last.gain
            last.log_p = (w.square().sum().clamp_min(1e-12) / coupling**2).log().double()
            for parent in reversed(self.states[:-1]):
                if not parent.children:
                    raise ValueError("Every predictive state must connect to the readout")
                terms = []
                for child, port in parent.children:
                    size = child.cost(port)
                    if parent.gain is not None and not isinstance(child, LinearState):
                        size = size / parent.gain.amin().square()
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
                    message = message / node.gain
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
        for node in self.states:
            if node.gain is not None:
                gain_grads.append((node.gain, rows(node.value * node.error).mean(0)))
            if isinstance(node, LinearState) and not hasattr(node, "delta"):
                continue
            for p, direction in node.learn():
                totals[p] = totals[p] + direction if p in totals else direction
        totals[readout.weight] = totals.get(readout.weight, 0) + rows(task).T @ rows(last.value)
        if readout.bias is not None:
            totals[readout.bias] = totals.get(readout.bias, 0) + rows(task).sum(0)
        directions = [
            tuple(totals[p] / n if p in totals else torch.zeros_like(p) for p in group)
            for group in groups
        ]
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
