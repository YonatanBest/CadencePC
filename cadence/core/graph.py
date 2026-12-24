"""Compile named predictive coding graphs into a topological execution plan."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from numbers import Integral

import numpy as np

from ..layers.base import BoundLayer
from ..layers.dense import Dense
from .config import Layer, LearningConfig, TransferConfig, check_count
from .numpy import Operation, Shape


@dataclass(frozen=True)
class Share:
    """Reuse a named node's operation and parameters, e.g. at another timestep."""

    name: str


@dataclass(frozen=True, init=False)
class Node:
    """A prediction and the ordered names of its parents."""

    operation: Layer | Operation | Share
    parents: tuple[str, ...]

    def __init__(self, operation: Layer | Operation | Share, *parents: str):
        if not isinstance(operation, (Layer, Operation, Share)):
            raise TypeError("A node requires a Layer, Operation or Share")
        if not parents or not all(isinstance(p, str) and p for p in parents):
            raise ValueError("Each node needs one or more named parents")
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "parents", parents)


def _shape(value: int | Shape) -> Shape:
    if isinstance(value, Integral):
        value = (value,)
    if not isinstance(value, tuple) or not value:
        raise ValueError("Expected a positive width or a nonempty shape tuple")
    for dim in value:
        check_count("dimension", dim)
    return tuple(map(int, value))


@dataclass(frozen=True)
class Plan:
    """State indices include inputs. Layer indices start at the first predicted state."""

    names: tuple[str, ...]
    shapes: tuple[Shape, ...]
    inputs: int
    parents: tuple[tuple[int, ...], ...]  # state indices per layer
    children: tuple[tuple[int, ...], ...]  # layer indices per layer
    groups: tuple[tuple[int, ...], ...]  # layer indices sharing each parameter set
    outputs: tuple[int, ...]  # state indices

    def arguments(self, states: Sequence[np.ndarray], i: int) -> tuple[np.ndarray, ...]:
        return tuple(states[j] for j in self.parents[i])

    def readout(self, states: Sequence[np.ndarray]):
        if len(self.outputs) == 1:
            return states[self.outputs[0]]
        return {self.names[j]: states[j] for j in self.outputs}


def compile_graph(
    inputs: Mapping[str, int | Shape],
    nodes: Mapping[str, Node],
    learning: LearningConfig,
    transfer: TransferConfig,
    rng: np.random.Generator,
    factors: np.random.Generator,
) -> tuple[Plan, tuple[BoundLayer, ...]]:
    if not inputs or not nodes or set(inputs).intersection(nodes):
        raise ValueError("Provide nonempty inputs and nodes with distinct names")
    if not all(isinstance(name, str) and name for name in (*inputs, *nodes)):
        raise ValueError("Graph names must be nonempty strings")
    sorter = TopologicalSorter()
    for name in inputs:
        sorter.add(name)
    sources = set()
    for name, node in nodes.items():
        if not isinstance(node, Node):
            raise TypeError("Graph entries must be Node instances")
        for p in node.parents:
            if p not in inputs and p not in nodes:
                raise ValueError(f"Unknown parent {p!r} of {name!r}")
            sources.add(p)
        sorter.add(name, *node.parents)
        if isinstance(node.operation, Share):
            source = node.operation.name
            if source not in nodes or isinstance(nodes[source].operation, Share):
                raise ValueError("Share must reference an original prediction node")
            sorter.add(name, source)
    try:
        order = tuple(name for name in sorter.static_order() if name in nodes)
    except CycleError as exc:
        raise ValueError("Graph contains a cycle. Unroll recurrence with Share.") from exc

    names = (*inputs, *order)
    indices = {name: i for i, name in enumerate(names)}
    n = len(inputs)
    shapes = [_shape(s) for s in inputs.values()]
    layers: list[BoundLayer] = []
    parents = []
    children: list[list[int]] = [[] for _ in order]
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(order):
        node = nodes[name]
        edges = tuple(indices[p] for p in node.parents)
        parents.append(edges)
        for j in edges:
            if j >= n:
                children[j - n].append(i)
        args = tuple(shapes[j] for j in edges)
        op = node.operation
        if isinstance(op, Share):
            original = indices[op.name] - n
            if args != tuple(shapes[j] for j in parents[original]):
                raise ValueError(f"Incompatible parent shapes for shared node {name!r}")
            layer = layers[original]
            groups[op.name].append(i)
        else:
            if isinstance(op, Layer):
                op = Dense(op)
            op = op.bind(*args)
            layer = BoundLayer(
                op,
                args,
                _shape(op.output_shape(*args)),
                output=name not in sources,
                learning=learning,
                transfer=transfer,
                rng=rng,
                factor_rng=factors,
            )
            groups[name] = [i]
        if layer.operation.requires_input and any(j >= n for j in edges):
            raise ValueError(f"{name!r} requires fixed graph inputs")
        shapes.append(layer.shape)
        layers.append(layer)

    plan = Plan(
        names,
        tuple(shapes),
        n,
        tuple(parents),
        tuple(map(tuple, children)),
        tuple(map(tuple, groups.values())),
        tuple(indices[name] for name in nodes if name not in sources),
    )
    return plan, tuple(layers)
