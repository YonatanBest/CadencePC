"""Local rules for a group of residual branches with one shared prediction error."""

import torch
from torch import nn
from torch.nn import functional as F

from .group_learning import autograd_prediction, linear_directions
from .local import State, rows


class ResidualGroup:
    """Record the predictions of a single group for one batch.

    Oja and frozen features keep the original identity-skip inference.
    Prediction-error branches use their own output error to learn all their
    parameters after relaxation. Derivatives never leave the branch.
    """

    def __init__(self, local_rate=0.01, *, learning_rule="oja", derivative="analytical"):
        if learning_rule not in ("oja", "prediction_error", "frozen"):
            raise ValueError("Expected oja, prediction_error or frozen")
        if derivative not in ("analytical", "local_autograd"):
            raise ValueError("Expected analytical or local_autograd")
        if derivative == "local_autograd" and learning_rule != "prediction_error":
            raise ValueError("local_autograd requires prediction_error")
        self.learning_rule = learning_rule
        self.derivative = derivative
        self._directions = []
        if local_rate <= 0:
            raise ValueError("Expected a positive relative feature learning rate")
        self.local_rate = local_rate
        self.features = []
        self.writes = []
        self.norms = []
        self.embeddings = []

    @torch.no_grad()
    def predict(self, module, *inputs):
        """One additive contribution to the group prediction.

        An analytical module implements local_prediction(*inputs) returning
        (prediction, directions). directions(error) yields (parameter, update)
        pairs before reduction. A local_autograd module needs only forward().
        """
        if self.learning_rule != "prediction_error":
            raise ValueError("Use prediction_error for an explicit group predictor")
        if self.derivative == "local_autograd":
            value, directions = autograd_prediction(module, inputs)
        else:
            if not callable(getattr(module, "local_prediction", None)):
                raise TypeError("Implement local_prediction or select local_autograd")
            value, directions = module.local_prediction(*(x.detach() for x in inputs))
            if not isinstance(value, torch.Tensor) or not callable(directions):
                raise TypeError("Expected a tensor and a parameter direction function")
        self._directions.append((value.shape, directions))
        return value.detach()

    @torch.no_grad()
    def embedding(self, ids, token, position=None):
        self.embeddings.append((ids, token.weight, position))
        value = token(ids)
        return value if position is None else value + position[: ids.shape[1]]

    @torch.no_grad()
    def normalize(self, x, layer):
        if self.learning_rule == "prediction_error":
            raise ValueError("Include normalization inside the module passed to predict()")
        value = layer(x)
        self.norms.append((layer, value))
        return value

    @torch.no_grad()
    def project(self, x, layer):
        if self.learning_rule == "prediction_error":
            raise ValueError("Use predict() for the complete branch including its projections")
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
            yield from linear_directions(layer, x, error * mask)
        for shape, directions in self._directions:
            if shape != error.shape:
                raise ValueError("Each additive predictor must match the group error shape")
            yield from directions(error)
        if self.learning_rule != "oja":
            return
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
            if getattr(layer, "bias", None) is not None:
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
            if group.learning_rule == "prediction_error":
                raise ValueError("Put normalization inside the prediction-error branch")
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
