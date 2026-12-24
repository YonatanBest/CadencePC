"""Public graph API, local derivatives and exact coordinate changes."""

import unittest
from copy import deepcopy
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from cadence import (
    Add,
    Cadence,
    Concat,
    ConsolidationConfig,
    Conv2D,
    Flatten,
    InferenceConfig,
    Layer,
    LearningConfig,
    Multiply,
    Node,
    Operation,
    Select,
    Share,
    TransferConfig,
)

ADAPT = LearningConfig(adaptive_w_lr=True, adaptive_v_lr=True)
PAIR = TransferConfig(enabled=True, adaptive=True)
SHORT = InferenceConfig(steps=4, step_size=0.04, momentum=0.2)


class Blend(Operation):
    """Two parents and a named parameter with a nonlinear effect."""

    def output_shape(self, left, right):
        if left != right:
            raise ValueError("Blend expects equal shapes")
        return left

    def initialize(self, rng, *shapes):
        return {"angle": np.full(shapes[0][-1], 0.45)}

    def forward(self, inputs, params):
        a = params["angle"]
        return inputs[0] * np.sin(a) + inputs[1] * np.cos(a)

    def feedback(self, inputs, params, delta):
        a = params["angle"]
        return delta * np.sin(a), delta * np.cos(a)

    def parameter_gradients(self, inputs, params, delta):
        a = params["angle"]
        g = delta * (inputs[0] * np.cos(a) - inputs[1] * np.sin(a))
        return {"angle": g.reshape(-1, g.shape[-1]).sum(0)}

    def parameter_response(self, inputs, params, direction):
        a = params["angle"]
        return (inputs[0] * np.cos(a) - inputs[1] * np.sin(a)) * direction["angle"]


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.x = self.rng.normal(size=(5, 3, 2))
        self.y = self.rng.normal(size=(5, 2))

    def test_tensor_dag_gradients_by_finite_differences(self):
        net = Cadence(
            inputs={"x": (3, 2)},
            nodes={
                "out": Node(Layer(2), "flat"),  # intentionally out of order
                "a": Node(Layer(2), "x"),
                "sq": Node(Multiply(), "a", "a"),
                "b": Node(Blend(), "sq", "a"),
                "skip": Node(Add(), "b", "a", "x"),
                "flat": Node(Flatten(), "skip"),
            },
            seed=8,
        )
        net.nodes["a"].latent.parameters[0][0, 0, 1] = 0.21
        self.check_gradients(net, self.x, self.y)
        self.assertEqual(net.shapes["flat"], (6,))
        self.assertEqual(net.shapes["b"], (3, 2))

    def check_gradients(self, net, x, target):
        # Freeze all other states to evaluate the actual local energy derivative.
        cfg = replace(SHORT, steps=0, init="random")
        start = net.infer(x, target, config=cfg, seed=5)
        moved = net.infer(x, target, config=replace(cfg, steps=1), seed=5)
        fixed = {name: start.state(name).copy() for name in net.nodes}
        batch = len(start.states[0])

        def energy():
            return net.infer(x, fixed, config=cfg).energy[-1]

        def derivative(value, offset):
            original = value.copy()
            value[...] = original + 1e-6 * offset
            high = energy()
            value[...] = original - 1e-6 * offset
            low = energy()
            value[...] = original
            return (high - low) / 2e-6

        for name in fixed.keys() - start.outputs.keys():
            direction = self.rng.normal(size=fixed[name].shape)
            actual = derivative(fixed[name], direction)
            step = (start.state(name) - moved.state(name)) / cfg.step_size
            self.assertAlmostEqual(actual, np.sum(step * direction) / batch, places=6)

        trained = deepcopy(net)
        trained.train_batch(x, fixed, config=cfg)
        for name, layer in net.nodes.items():
            for key, value in layer.params.items():
                direction = self.rng.normal(size=value.shape)
                actual = derivative(value, direction)
                step = (value - trained.nodes[name].params[key]) / layer.learning.w_lr
                self.assertAlmostEqual(actual, np.sum(step * direction), places=6)
            if layer.latent is not None:
                value = layer.latent.parameters[0]
                direction = self.rng.normal(size=value.shape)
                actual = derivative(value, direction)
                step = (value - trained.nodes[name].latent.parameters[0]) / layer.learning.v_lr
                self.assertAlmostEqual(actual, np.sum(step * direction), places=6)

    def test_convolution_feedback_and_gradients(self):
        x = self.rng.normal(size=(3, 4, 5, 2))
        net = Cadence(
            (4, 5, 2),
            [Layer(3), Conv2D(Layer(2), kernel_size=2), Flatten(), Layer(2)],
            learning=LearningConfig(v_lr=0.001),
            seed=10,
        )
        self.check_gradients(net, x, self.y[:3])
        self.assertEqual(net.shapes["layer_1"], (3, 4, 2))
        kernel = net.layers[1]
        data = net.layers[0].forward(x)
        expected = np.tanh(np.einsum("bijc,ijco->bo", data[:, :2, :2], kernel.W) + kernel.b)
        assert_allclose(kernel.forward(data)[:, 0, 0], expected)

    def test_multi_input_heads_and_intermediate_clamp(self):
        net = Cadence(
            inputs={"a": 2, "b": 2},
            nodes={
                "join": Node(Concat(), "a", "b"),
                "hidden": Node(Layer(3), "join"),
                "left": Node(Layer(2), "hidden"),
                "right": Node(Layer(1), "hidden"),
            },
            seed=11,
            training=SHORT,
        )
        inputs = {"b": self.y, "a": self.x[:, 0]}
        pred = net.predict(inputs, mode="one_pass")
        self.assertEqual(list(pred), ["left", "right"])
        joined = np.concatenate((self.x[:, 0], self.y), axis=1)
        h = np.tanh(joined @ net.nodes["hidden"].W)
        assert_allclose(pred["left"], h @ net.nodes["left"].W)
        clamps = {"join": joined, "left": self.y}
        trace = net.infer(inputs, clamps)
        assert_array_equal(trace.state("join"), joined)
        assert_array_equal(trace.output["left"], self.y)
        self.assertEqual(trace.outputs["right"].shape, (5, 1))
        self.assertAlmostEqual(trace.energy[-1], trace.example_energies.mean())
        net.fit(inputs, {"left": self.y, "right": self.y[:, :1]}, batch_size=2, epochs=2)
        self.assertEqual(net.batches_trained, 6)
        for mode in ("multi_pass", "one_pass"):
            self.assertEqual(net.predict(inputs, mode=mode)["left"].shape, (5, 2))
        with self.assertRaises(ValueError):
            net.infer(inputs, self.y)
        with self.assertRaises(ValueError):
            net.infer(self.y)

    def test_unrolled_cell_shares_and_sums_gradients(self):
        nodes = {
            "x0": Node(Select(0), "sequence"),
            "x1": Node(Select(1), "sequence"),
            "in0": Node(Concat(), "x0", "initial"),
            "h0": Node(Layer(2), "in0"),
            "in1": Node(Concat(), "x1", "h0"),
            "h1": Node(Share("h0"), "in1"),
            "out": Node(Layer(2, use_v=False), "h1"),
        }
        inputs = {"sequence": self.x, "initial": np.zeros_like(self.y)}
        net = Cadence(
            inputs={"sequence": (3, 2), "initial": 2},
            nodes=nodes,
            seed=6,
            training=SHORT,
            learning=LearningConfig(v_lr=0.003),
        )
        self.assertIs(net.nodes["h0"], net.nodes["h1"])
        self.assertEqual(net.parameter_count, 4 * 2 + 2 + 4 + 2 * 2 + 2)
        cell = net.nodes["h0"]
        h = inputs["initial"]
        for t in range(2):
            h = np.tanh(np.concatenate((self.x[:, t], h), axis=1) @ cell.W + cell.b)
        assert_allclose(net.predict(inputs, mode="one_pass"), h @ net.nodes["out"].W)
        before = deepcopy(net)
        trace = net.train_batch(inputs, self.y)
        dw, dv = np.zeros_like(cell.W), np.zeros_like(cell.V)
        for t in range(2):
            j = list(net.nodes).index(f"h{t}")
            dw += trace.state(f"in{t}").T @ trace.deltas[j]
            dv += trace.state(f"h{t}").T @ trace.errors[j]
        assert_allclose(cell.W, before.nodes["h0"].W + 0.02 * dw / len(self.y))
        assert_allclose(cell.V, np.eye(2) - 0.003 * dv / len(self.y))
        self.assertIs(net.nodes["h0"], net.nodes["h1"])

    def test_custom_adaptive_learning_and_atomic_invalid_gradient(self):
        net = Cadence(
            inputs={"x": (3, 2), "y": (3, 2)},
            nodes={"z": Node(Blend(), "x", "y")},
            learning=ADAPT,
        )
        x = {"x": self.x, "y": self.x * 0.5}
        before = net.nodes["z"].params["angle"].copy()
        history = net.fit(x, self.x * 0.1, epochs=4)
        self.assertLess(history[-1], history[0])
        self.assertFalse(np.array_equal(before, net.nodes["z"].params["angle"]))

        class Bad(Blend):
            def parameter_gradients(self, inputs, params, delta):
                return {"angle": np.ones((1,))}

        broken = Cadence(
            inputs={"x": (3, 2)}, nodes={"h": Node(Layer(2), "x"), "z": Node(Bad(), "x", "h")}
        )
        weight = broken.nodes["h"].W.copy()
        with self.assertRaisesRegex(ValueError, "gradients"):
            broken.train_batch(self.x, self.x)
        assert_array_equal(broken.nodes["h"].W, weight)
        self.assertEqual(broken.batches_trained, 0)

    def test_transfer_and_folding_cover_every_branch(self):
        net = Cadence(
            inputs={"image": (5, 4, 2)},
            nodes={
                "features": Node(Conv2D(Layer(4, rank="auto"), 2), "image"),
                "pixels": Node(Layer(2, structure="diagonal"), "features"),
                "patches": Node(Conv2D(Layer(3), 2), "features"),
            },
            seed=5,
            learning=ADAPT,
            training=SHORT,
            post_training=SHORT,
            transfer=PAIR,
        )
        x = self.rng.normal(size=(3, 5, 4, 2))
        net.train_batch(
            x, {k: self.rng.normal(size=v.shape) for k, v in net.equilibrium(x).items()}
        )
        probe = self.rng.normal(size=x.shape)
        expected = net.equilibrium(probe)
        before = deepcopy(net)
        net.transfer_batch(x)
        self.assertGreater(net.nodes["features"].current_transfer_rate, 0)
        for name in expected:
            self.assertGreater(np.linalg.norm(before.nodes[name].W - net.nodes[name].W), 0)
            assert_allclose(net.equilibrium(probe)[name], expected[name], atol=1e-12)
        net.consolidate(0.35)
        net.consolidate()
        for name in expected:
            assert_allclose(
                net.predict(probe, mode="one_pass")[name], expected[name], atol=1e-12
            )

    def test_mixed_receivers_never_partially_transfer(self):
        net = Cadence(
            inputs={"x": 2},
            nodes={
                "first": Node(Layer(2), "x"),
                "branch": Node(Layer(2), "first"),
                "sum": Node(Add(), "branch", "x"),
                "other": Node(Layer(2), "branch"),
            },
            seed=6,
            transfer=PAIR,
            training=SHORT,
            post_training=SHORT,
            consolidation=ConsolidationConfig(every=1, fraction=0.15),
        )
        net.train_batch(self.y, {"sum": self.y, "other": self.y})
        self.assertEqual(net.nodes["branch"].current_transfer_rate, 0)
        before = deepcopy(net)
        with self.assertRaisesRegex(ValueError, "branch"):
            net.consolidate()
        for a, b in zip(net.layers, before.layers, strict=True):
            if a.latent:
                assert_array_equal(a.W, b.W)
                assert_array_equal(a.V, b.V)
        net.transfer_batch(self.y)
        net.consolidate(indices=net.transferable_indices)
        for name in ("other", "sum"):
            assert_allclose(
                net.equilibrium(self.y)[name], before.equilibrium(self.y)[name], atol=1e-12
            )
        with self.assertRaisesRegex(ValueError, "Growth"):
            net.grow(1, 3)

    def test_flatten_consolidates_each_channel_at_every_position(self):
        net = Cadence(
            (4, 5, 2),
            [Conv2D(4, 2, rank=2), Flatten(), Layer(3)],
            learning=ADAPT,
            transfer=PAIR,
            training=SHORT,
            post_training=SHORT,
            seed=32,
        )
        x = self.rng.normal(size=(6, 4, 5, 2))
        net.train_batch(x, self.rng.normal(size=(6, 3)))
        before = net.equilibrium(x)
        self.assertEqual(net.transferable_indices, (0, 2))
        net.transfer_batch(x)
        self.assertGreater(net.layers[0].current_transfer_rate, 0)
        assert_allclose(net.equilibrium(x), before, atol=1e-12)
        net.consolidate()
        assert_allclose(net.predict(x, mode="one_pass"), before, atol=1e-12)

    def test_linear_source_can_fold_into_itself_before_add(self):
        net = Cadence(
            inputs={"x": 2},
            nodes={
                "a": Node(Layer(2, activation="linear"), "x"),
                "residual": Node(Add(), "x", "a"),
            },
            seed=33,
            transfer=PAIR,
        )
        net.train_batch(self.y, 2 * self.y)
        before = net.equilibrium(self.y)
        net.transfer_batch(self.y)
        net.consolidate()
        assert_allclose(net.predict(self.y, mode="one_pass"), before, atol=1e-12)

    def test_adaptive_tensor_exits_preserve_batch_order(self):
        net = Cadence(
            (3, 2),
            [Layer(3, bias=False, rank=1), Layer(2, bias=False)],
            seed=10,
            training=SHORT,
            prediction=InferenceConfig(adaptive_t=True, steps=80, check_every=1),
        )
        net.train_batch(self.x, self.x * 0.5)
        self.x[1] = 0
        batch = net.infer(self.x)
        self.assertEqual(batch.steps[1], 0)
        self.assertGreater(batch.steps.max(), 0)
        for i, row in enumerate(self.x):
            single = net.infer(row[None])
            self.assertEqual(single.steps[0], batch.steps[i])
            assert_allclose(single.output[0], batch.output[i], atol=1e-12)
        self.assertAlmostEqual(batch.energy[-1], batch.example_energies.mean())

    def test_invalid_graph_and_batches(self):
        for nodes in (
            {"a": Node(Layer(2), "b"), "b": Node(Layer(2), "a")},
            {"a": Node(Layer(2), "missing")},
            {"x": Node(Layer(2), "x")},
            {"a": Node(Share("bad"), "x")},
            {"a": Node(Layer(3), "x"), "b": Node(Share("a"), "a")},
            {"a": Node(Layer(3), "x"), "b": Node(Add(), "x", "a")},
        ):
            with self.assertRaises(ValueError):
                Cadence(inputs={"x": 2}, nodes=nodes)
        net = Cadence((3, 2), [Flatten(), Layer(2)])
        for bad in (self.y, self.x[:0], self.x[:, :2], self.x * np.nan):
            with self.assertRaises(ValueError):
                net.infer(bad)
        for target in ({}, {"bad": self.y}, {"input": self.x}, self.y[:2]):
            with self.assertRaises(ValueError):
                net.train_batch(self.x, target)
