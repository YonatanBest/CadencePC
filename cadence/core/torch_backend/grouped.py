"""Local rules for a group of residual branches with one shared prediction error."""

import torch
from torch import nn
from torch.nn import functional as F

from .local import State, rows


class ResidualGroup:
    """Record a single forward pass. No differentiation through the group.

    Embeddings and branch outputs all write directly into the residual sum.
    They use the group's error in those coordinates (identity feedback).
    Internal features use a local subspace learning rule, without the label,
    the group error, or any downstream weight. Normalizers regulate moments.
    Build a fresh group per batch, and run its forward pass in inference mode.
    """

    def __init__(self, local_rate=0.01):
        if local_rate <= 0:
            raise ValueError("Expected a positive relative feature learning rate")
        self.local_rate = local_rate
        self.features = []
        self.writes = []
        self.norms = []
        self.embeddings = []

    @torch.no_grad()
    def embedding(self, ids, token, position=None):
        self.embeddings.append((ids, token.weight, position))
        value = token(ids)
        return value if position is None else value + position[: ids.shape[1]]

    @torch.no_grad()
    def normalize(self, x, layer):
        value = layer(x)
        self.norms.append((layer, value))
        return value

    @torch.no_grad()
    def project(self, x, layer):
        if type(layer) is not nn.Linear:
            raise TypeError("Expected a single feature projection")
        value = layer(x)
        self.features.append((layer, x, value))
        return value

    @torch.no_grad()
    def write(self, residual, x, layer, dropout=None):
        if type(layer) is not nn.Linear:
            raise TypeError("Expected a single residual projection")
        value = layer(x)
        if value.shape != residual.shape:
            raise ValueError("Residual and projection shapes must match")
        mask = 1.0
        if dropout is not None and dropout.training and dropout.p:
            mask = dropout(torch.ones_like(value))
        self.writes.append((layer, x, mask))
        return residual + value * mask

    def updates(self, error):
        # LocalGraph divides every sum by the number of training positions.
        for ids, table, position in self.embeddings:
            words = torch.zeros_like(table)
            words.index_add_(0, ids.flatten(), rows(error))
            yield table, words
            if position is not None:
                pos = torch.zeros_like(position)
                pos[: ids.shape[1]] = error.sum(0)
                yield position, pos
        for layer, x, mask in self.writes:
            delta = rows(error * mask)
            yield layer.weight, delta.T @ rows(x)
            if layer.bias is not None:
                yield layer.bias, delta.sum(0)
        for layer, x, value in self.features:
            # Oja's subspace rule. The reconstruction uses only this layer's
            # own weight. It never propagates an error to an earlier layer.
            activity = rows(value)
            residual = rows(x) - activity @ layer.weight
            yield layer.weight, self.local_rate * (activity.T @ residual)
            if layer.bias is not None:
                yield layer.bias, -self.local_rate * activity.sum(0)
        for layer, value in self.norms:
            activity = rows(value)
            yield layer.weight, self.local_rate * (1 - activity.square()).sum(0)
            if layer.bias is not None:
                yield layer.bias, -self.local_rate * activity.sum(0)


class GroupState(State):
    """The output of a residual group is a single adjustable PC state."""

    def __init__(self, group, value, norm, gain, residual_parent=None):
        if type(group) is not ResidualGroup:
            raise TypeError("Expected explicit residual learning rules")
        if residual_parent is not None and (
            norm is not None or value.shape != residual_parent.initial.shape
        ):
            raise ValueError("A residual parent requires an unnormalized identity path")
        self.group = group
        self.norm = norm
        if norm is not None:
            self.normalized = F.layer_norm(value, norm.normalized_shape, eps=norm.eps)
            value = norm(value)
        parents = () if residual_parent is None else (residual_parent,)
        super().__init__(parents, value, gain)

    def refresh(self, displacement):
        # Only the identity skip carries messages between groups. Branch
        # features stay fixed at their feedforward values during relaxation.
        self.change = displacement

    def feedback(self):
        self.messages = (self.error,)

    def learn(self):
        if self.norm is not None:
            yield self.norm.weight, rows(self.error * self.normalized).sum(0)
            if self.norm.bias is not None:
                yield self.norm.bias, rows(self.error).sum(0)
        yield from self.group.updates(self.error)
