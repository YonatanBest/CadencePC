"""Numerical derivatives, reference comparisons, and solver integration checks."""

import importlib.util
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import cadence as c
from cadence.core.config import ACTIVATIONS
from cadence.core.initialization import INITIALIZERS
from cadence.operations.activations import activate, activation_product

ADAPT = c.LearningConfig(adaptive_w_lr=True, adaptive_v_lr=True)
SHORT = c.InferenceConfig(steps=4, step_size=0.04, momentum=0.25)


class OperationChecks:
    def setUp(self):
        self.rng = np.random.default_rng(47)

    def check_operation(self, op, *shapes, training=False):
        # Check VJPs and the adaptive JVP independently using centered differences.
        op = op.bind(*shapes)
        shape = op.output_shape(*shapes)
        if training:
            op = op.for_batch(shape, 3, self.rng)
        params = op.initialize(self.rng, *shapes)
        xs = tuple(self.rng.normal(size=(3, *s)) for s in shapes)
        y = op.forward(xs, params)
        self.assertEqual(y.shape, (3, *shape))
        dy = self.rng.normal(size=y.shape)
        dx = tuple(self.rng.normal(size=x.shape) for x in xs)
        gradients = op.feedback(xs, params, dy)
        self.assertEqual(len(gradients), len(xs))
        eps = 1e-6

        def shifted(step):
            xx = tuple(x + step * d for x, d in zip(xs, dx, strict=True))
            return op.forward(xx, params)

        numerical = np.sum(dy * (shifted(eps) - shifted(-eps))) / (2 * eps)
        analytical = sum(np.sum(g * d) for g, d in zip(gradients, dx, strict=True))
        assert_allclose(analytical, numerical, rtol=1e-5, atol=2e-7)
        if not params:
            return
        dp = {k: self.rng.normal(size=p.shape) for k, p in params.items()}

        def trial(step):
            return op.forward(xs, {k: p + step * dp[k] for k, p in params.items()})

        jvp = (trial(eps) - trial(-eps)) / (2 * eps)
        assert_allclose(op.parameter_response(xs, params, dp), jvp, rtol=1e-5, atol=2e-7)
        gp = op.parameter_gradients(xs, params, dy)
        assert_allclose(
            sum(np.sum(gp[k] * dp[k]) for k in params), np.sum(dy * jvp), rtol=1e-5, atol=2e-7
        )


class FundamentalTests(OperationChecks, unittest.TestCase):
    def test_positional_encoding(self):
        for width in (4, 5):
            shape = (3, width)
            for learned in (False, True):
                self.check_operation(c.PositionalEncoding(learned), shape)
            net = c.Cadence(shape, [c.PositionalEncoding()])
            x = np.zeros((2, *shape))
            result = net.predict(x, mode="one_pass")
            assert_array_equal(result[0, 0], np.arange(width) % 2)
            assert_allclose(result[1, 1, :2], [np.sin(1), np.cos(1)])
        net = c.Cadence(3, [c.Embedding(5, 4), c.PositionalEncoding(learned=True)], seed=9)
        before = net.layers[-1].params["positions"].copy()
        net.train_batch([[1, 1, 2]], np.zeros((1, 3, 4)), config=SHORT)
        self.assertFalse(np.array_equal(before, net.layers[-1].params["positions"]))

    def test_activation_jacobians(self):
        for name in sorted(ACTIVATIONS - {"auto"}):
            with self.subTest(name=name):
                self.check_operation(c.Activation(name), (2, 4))
                x = self.rng.normal(size=(3, 4))
                v = self.rng.normal(size=x.shape)
                product = activation_product(name, x, activate(name, x), v, transpose=False)
                diff = (activate(name, x + 1e-6 * v) - activate(name, x - 1e-6 * v)) / 2e-6
                assert_allclose(product, diff, atol=1e-7)
                self.assertTrue(
                    np.isfinite(activate(name, np.array([[-1000.0, 0, 1000.0]]))).all()
                )
                net = c.Cadence(
                    4,
                    [c.Layer(4, activation=name), c.Dense(2)],
                    learning=ADAPT,
                    training=SHORT,
                    seed=1,
                )
                net.train_batch(x, x[:, :2])
                self.assertLessEqual(
                    net.layers[0].stats.energy_after, net.layers[0].stats.energy_before
                )
        for op in (c.PReLU(), c.GLU(), c.SwiGLU()):
            self.check_operation(op, (2, 6))

    def test_initializers(self):
        for method in INITIALIZERS:
            with self.subTest(method=method):
                spec = c.Layer(4, initializer=method, bias_initializer="ones")
                a, b = (c.Cadence(7, [spec], seed=7).layers[0] for _ in range(2))
                assert_array_equal(a.W, b.W)
                assert_array_equal(a.b, 1)
                self.assertTrue(np.isfinite(a.W).all())
                if method == "orthogonal":
                    assert_allclose(a.W.T @ a.W, np.eye(4), atol=1e-12)
        with self.assertRaises(ValueError):
            c.Layer(4, initializer="invalid")

    def test_dense_and_transformer_call_compatibility(self):
        spec = c.Layer(4, bias=False)
        self.assertEqual(c.Dense(spec=spec), c.Dense(4, bias=False))
        self.assertEqual(c.TransformerBlock(2, False, 12).ff_dim, 12)
        with self.assertRaises(TypeError):
            c.Dense(3, spec=spec)

    def test_coupled_activation_guards(self):
        for name in ("softmax", "log_softmax"):
            net = c.Cadence(3, [c.Dense(4, activation=name), c.Dense(2)], seed=7)
            before = net.predict(np.eye(3))
            with self.assertRaises(ValueError):
                net.grow(1, 6)
            assert_array_equal(net.predict(np.eye(3)), before)
            with self.assertRaises(ValueError):
                c.Cadence(3, [c.Activation(name)], loss="cross_entropy")
            with self.assertRaises(ValueError):
                c.Cadence(3, [c.Dense(3, activation=name, use_v=False)], loss="cross_entropy")

    def test_depthwise_channels_and_rank(self):
        op = c.DepthwiseConv2D(3, rank=2)
        shape = (5, 4, 3)
        self.assertEqual(op.output_shape(shape), (3, 2, 3))
        params = op.initialize(self.rng, shape)
        self.assertEqual(params["W"].shape, (3, 3, 1, 3))
        x = (self.rng.normal(size=(2, *shape)),)
        assert_allclose(op.forward(x, params), op.bind(shape).forward(x, params))
        net = c.Cadence(shape, [op])
        self.assertEqual(net.layers[0].rank, 2)
        with self.assertRaises(ValueError):
            c.Cadence((5, 4, 1), [op])
        with self.assertRaises(ValueError):
            c.DepthwiseConv2D(groups=2)

    def test_penalties_decay_and_clipping(self):
        cfg = c.LearningConfig(w_lr=0.1, l1=0.2, l2=0.5, weight_decay=0.03, clip_norm=0.25)
        net = c.Cadence(1, [c.Layer(1, use_v=False, initializer="ones")], learning=cfg)
        net.train_batch([[1.0]], [[1.0]])
        layer = net.layers[0]
        assert_allclose(layer.W, 1 - 0.1 * (0.25 + 0.03))
        assert_allclose(layer.b, 0.0)
        self.assertAlmostEqual(layer.stats.energy_before, 0.45)
        for key in ("l1", "l2", "weight_decay", "clip_norm"):
            with self.assertRaises(ValueError):
                c.LearningConfig(**{key: -1})
        net = c.Cadence(
            1, [c.Layer(1)], learning=c.LearningConfig(clip_norm=0.05, v_lr=0.1), seed=7
        )
        net.train_batch([[1.0]], [[20.0]])
        self.assertAlmostEqual(net.layers[0].V.item(), 1 - 0.005)

    def test_convolution_derivatives(self):
        for op, shape in (
            (c.Conv1D(4, 3, padding="same", stride=2, dilation=2, groups=2), (6, 4)),
            (c.Conv2D(6, (2, 3), padding="same", stride=(2, 1), groups=2), (5, 6, 4)),
            (c.Conv3D(3, (2, 1, 2), padding=(1, 0, 1)), (3, 4, 2, 2)),
            (c.ConvTranspose1D(2, 3, padding=1, stride=2), (4, 3)),
            (
                c.ConvTranspose2D(6, (2, 3), stride=2, dilation=2, padding="same", groups=2),
                (3, 4, 4),
            ),
            (c.ConvTranspose3D(2, 2, stride=2), (2, 2, 3, 2)),
            (c.DepthwiseConv2D(3, padding="same", depth_multiplier=2), (4, 5, 3)),
            (c.SeparableConv2D(4, 2, depth_multiplier=2, stride=2), (5, 6, 3)),
        ):
            with self.subTest(op=op):
                self.check_operation(op, shape)

    def test_pooling_upsampling_and_tensor_derivatives(self):
        for dimensions in (1, 2, 3):
            shape = (4,) * dimensions + (2,)
            for mode in ("Max", "Avg"):
                for prefix, args in (("", (3, 1, "same")), ("Global", ()), ("Adaptive", (3,))):
                    name = f"{prefix}{mode}Pool{dimensions}D"
                    with self.subTest(op=name):
                        self.check_operation(getattr(c, name)(*args), shape)
            self.check_operation(getattr(c, f"Upsample{dimensions}D")(2), shape)
        self.check_operation(c.Permute((2, 0, 1)), (2, 3, 5))
        self.check_operation(c.Unflatten((3, 2)), (6,))
        self.check_operation(c.Reshape((-1, 4)), (2, 2, 3))
        self.check_operation(c.Stack(-1), (2, 3), (2, 3))
        self.check_operation(c.Mean(1), (2, 3))
        self.check_operation(c.Concat(0), (2, 3), (4, 3))
        for op in (c.Reshape((7,)), c.Permute((0, 0)), c.AvgPool1D(12)):
            with self.assertRaises(ValueError):
                c.Cadence((3, 2), [op])

    def test_normalization_derivatives(self):
        for op, shape in (
            (c.BatchNorm1D(), (3,)),
            (c.BatchNorm1D(), (4, 3)),
            (c.BatchNorm2D(), (4, 3, 2)),
            (c.BatchNorm3D(), (2, 3, 4, 2)),
            (c.GroupNorm(2), (2, 3, 4)),
            (c.RMSNorm(), (3, 2)),
            (c.InstanceNorm(), (3, 2, 4)),
            (c.WeightNorm(c.Layer(4)), (3,)),
            (c.SpectralNorm(c.Conv2D(4, 2)), (4, 3, 2)),
        ):
            with self.subTest(op=op):
                self.check_operation(op, shape, training=True)

    def test_batchnorm_live_statistics_and_atomic_commit(self):
        net = c.Cadence(
            3,
            [c.BatchNorm1D(momentum=0.25), c.Layer(2)],
            seed=0,
            training=replace(SHORT, adaptive_t=True, check_every=1),
        )
        x = self.rng.normal(1, 2, size=(6, 3))
        y = self.rng.normal(size=(6, 2))
        trace = net.infer(x, y, config=c.InferenceConfig(steps=0, init="forward"))
        assert_allclose(trace.states[1], (x - x.mean(0)) / np.sqrt(x.var(0) + 1e-5))
        self.assertIsNone(net.layers[0].operation.running_mean)
        result = net.train_batch(x, y)
        self.assertEqual(np.ptp(result.steps), 0)
        op = net.layers[0].operation
        assert_allclose(op.running_mean, 0.25 * x.mean(0))
        assert_allclose(op.running_var, 0.75 + 0.25 * x.var(0))
        for mode in ("one_pass", "multi_pass"):
            assert_allclose(
                net.predict(x[:1], mode=mode), net.predict(x, mode=mode)[:1], atol=1e-11
            )
        with patch("cadence.model.transfer", side_effect=FloatingPointError):
            with self.assertRaises(FloatingPointError):
                net.train_batch(x + 1, y)
        self.assertIs(net.layers[0].operation, op)

    def test_dropout_masks_are_fixed_and_aligned(self):
        x = np.ones((24, 3, 4))
        for op in (c.Dropout(0.5), c.SpatialDropout(0.5), c.DropPath(0.5)):
            net = c.Cadence((3, 4), [op, c.Dense(2, use_v=False)], seed=3)
            y = np.zeros((24, 3, 2))
            cfg = c.InferenceConfig(init="forward", steps=0)
            start = net.infer(x, y, config=cfg, seed=17)
            z = start.states[1]
            self.assertEqual(set(np.unique(z)), {0.0, 2.0})
            if isinstance(op, c.SpatialDropout):
                assert_array_equal(z[:, 0], z[:, 2])
            if isinstance(op, c.DropPath):
                assert_array_equal(z[:, 0, 0], z[:, 2, 3])
            end = net.infer(
                x, y, config=replace(cfg, steps=6, adaptive_t=True, check_every=1), seed=17
            )
            assert_allclose(end.states[1] - end.errors[0], z, atol=1e-14)
            if isinstance(op, c.DropPath):
                self.assertGreater(np.ptp(end.steps), 0)
            net.train_batch(x, y, config=cfg, seed=17)
            assert_array_equal(net.infer(x, config=cfg).states[1], x)
            self.assertIsNone(net.layers[0].operation._mask)
        with self.assertRaises(ValueError):
            c.Cadence(3, [c.Dropout(1.0)])

    def test_output_losses_and_latent_gradients(self):
        x = self.rng.normal(size=(4, 3))
        for name in ("cross_entropy", "kl_divergence", "binary_cross_entropy", "mae", "huber"):
            with self.subTest(name=name):
                net = c.Cadence(
                    3,
                    [c.Dense(4), c.Layer(3)],
                    loss=c.Loss(name, delta=0.7),
                    seed=2,
                    learning=c.LearningConfig(w_lr=1e-3, v_lr=1e-3),
                )
                a, b = net.layers
                b.latent.parameters[0][0, 1, 0] = 0.18
                target = np.eye(3)[[0, 1, 2, 1]]
                if name in ("huber", "mae"):
                    target = target * 4 - 0.32
                cfg = replace(SHORT, steps=0)
                start = net.infer(x, target, config=cfg, seed=7)
                moved = net.infer(x, target, config=replace(cfg, steps=1), seed=7)
                h = start.states[1].copy()

                def energy_at_fixed_state(x=x, target=target, h=h, net=net):
                    return net.infer(x, {"layer_0": h, "layer_1": target}).energy[-1]

                trained = deepcopy(net)
                trained.train_batch(x, target, config=cfg, seed=7)
                for value, step in (
                    (b.W, (b.W - trained.layers[-1].W) / 1e-3),
                    (b.latent.parameters[0], (b.V - trained.layers[-1].V)[None] / 1e-3),
                    (h, (h - moved.states[1]) / SHORT.step_size / len(x)),
                ):
                    direction = self.rng.normal(size=value.shape)
                    before = value.copy()
                    value[...] = before + direction * 1e-6
                    high = energy_at_fixed_state()
                    value[...] = before - direction * 1e-6
                    low = energy_at_fixed_state()
                    value[...] = before
                    assert_allclose((high - low) / 2e-6, np.sum(step * direction), atol=1e-7)
                self.assertAlmostEqual(start.energy[-1], start.example_energies.mean())
                self.assertAlmostEqual(
                    start.energy[-1], sum(layer.stats.energy_before for layer in trained.layers)
                )

    def test_per_head_class_indices_and_readout_validation(self):
        net = c.Cadence(
            inputs={"x": 2},
            nodes={"category": c.Node(c.Layer(3), "x"), "flag": c.Node(c.Layer(1), "x")},
            loss={"category": "cross_entropy", "flag": "binary_cross_entropy"},
            learning=ADAPT,
            seed=4,
        )
        x = np.eye(2)
        y = {"category": np.array([1, 2]), "flag": np.array([0, 1])}
        start = net.infer(x, y)
        assert_array_equal(start.state("category"), np.eye(3)[[1, 2]])
        history = net.fit(x, y, epochs=5, batch_size=2)
        self.assertLess(history[-1], history[0])
        for invalid in ([3, 0], [0, 1.5], np.ones((2, 3))):
            with self.assertRaises(ValueError):
                net.train_batch(x, dict(y, category=invalid))
        scores = np.array([[1000.0, -1000.0]])
        values, _ = c.Loss("cross_entropy").evaluate(scores, np.array([[0.0, 1.0]]))
        assert_allclose(values, 2000.0)

    def test_branch_transfer_and_group_guards(self):
        for op in (c.Conv1D(4, 3, padding="same"), c.ConvTranspose1D(4, 1)):
            net = c.Cadence(
                (4, 2),
                [c.Dense(4), op],
                seed=5,
                training=SHORT,
                transfer=c.TransferConfig(enabled=True),
                learning=ADAPT,
            )
            x = self.rng.normal(size=(3, 4, 2))
            net.train_batch(x, self.rng.normal(size=(3, 4, 4)))
            ref = net.equilibrium(x)
            net.transfer_batch(x)
            net.consolidate()
            assert_allclose(net.predict(x, mode="one_pass"), ref, atol=1e-12)
        net = c.Cadence((4, 4, 2), [c.Layer(2), c.Conv2D(2, 2, groups=2)])
        self.assertEqual(net.transferable_indices, ())
        with self.assertRaises(ValueError):
            net.consolidate()

    def test_cnn_end_to_end(self):
        net = c.Cadence(
            (6, 6, 1),
            [
                c.Conv2D(4, 3, padding="same", activation="gelu", initializer="he_normal"),
                c.BatchNorm2D(),
                c.MaxPool2D(),
                c.SpatialDropout(0.25),
                c.SeparableConv2D(4, 3, padding="same"),
                c.GlobalAvgPool2D(),
                c.Dense(2),
            ],
            loss="cross_entropy",
            training=SHORT,
            learning=ADAPT,
            seed=3,
        )
        x = self.rng.normal(size=(6, 6, 6, 1))
        out = net.train_batch(x, [0, 1, 1, 0, 0, 1])
        self.assertTrue(np.isfinite(out.energy).all())
        for layer in net.layers:
            self.assertLessEqual(layer.stats.energy_after, layer.stats.energy_before + 1e-12)
        self.assertEqual(net.predict(x, mode="one_pass").shape, (6, 2))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install the torch extra")
class TorchReferenceTests(OperationChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_spatial_outputs_and_feedback(self):
        import torch
        from torch.nn import functional as F

        rng = np.random.default_rng(3)
        x = rng.normal(size=(3, 6, 7, 4))
        # stride (2,2) and a 3x2 kernel place one extra pad on the bottom and right.
        for op in (
            c.Conv2D(6, (3, 2), stride=2, padding="same", groups=2),
            c.ConvTranspose2D(3, (3, 2), stride=2, padding=1),
            c.MaxPool2D(3, stride=1),
            c.AvgPool2D(3, stride=1),
            c.AdaptiveAvgPool2D((3, 4)),
            c.AdaptiveMaxPool2D((3, 4)),
        ):
            with self.subTest(op=op):
                p = op.initialize(rng, x.shape[1:])
                a = torch.tensor(x, requires_grad=True)
                source = a.movedim(-1, 1)
                if p:
                    w = torch.tensor(p["W"], requires_grad=True)
                    b = torch.tensor(p["b"], requires_grad=True)
                    if op.transpose:
                        ref = F.conv_transpose2d(
                            source, w.permute(2, 3, 0, 1), b, stride=2, padding=1
                        )
                    else:
                        ref = F.conv2d(
                            F.pad(source, (0, 1, 0, 1)),
                            w.permute(3, 2, 0, 1),
                            b,
                            stride=2,
                            groups=2,
                        )
                elif isinstance(op, c.AdaptiveMaxPool2D):
                    ref = (
                        F.adaptive_avg_pool2d(source, (3, 4))
                        if op.average
                        else F.adaptive_max_pool2d(source, (3, 4))
                    )
                else:
                    ref = (
                        F.avg_pool2d(source, 3, stride=1)
                        if op.average
                        else F.max_pool2d(source, 3, stride=1)
                    )
                ref = ref.movedim(1, -1)
                assert_allclose(op.forward((x,), p), ref.detach().numpy(), atol=1e-12)
                d = rng.normal(size=ref.shape)
                ref.backward(torch.tensor(d))
                assert_allclose(op.feedback((x,), p, d)[0], a.grad.numpy(), atol=1e-12)
                if p:
                    grads = op.parameter_gradients((x,), p, d)
                    assert_allclose(grads["W"], w.grad.numpy(), atol=1e-12)
                    assert_allclose(grads["b"], b.grad.numpy(), atol=1e-12)

    def test_cross_attention_derivatives_and_training(self):
        op = c.CrossAttention(heads=2, dropout=0.2)
        self.check_operation(op, (3, 4), (5, 6), training=True)
        self.check_operation(op, (3, 4), (5, 6), (5, 2), training=True)
        with self.assertRaises(ValueError):
            op.bind((3, 4), (5, 6), (4, 2))
        net = c.Cadence(
            inputs={"query": (3, 4), "memory": (5, 6)},
            nodes={
                "positions": c.Node(c.PositionalEncoding(), "query"),
                "context": c.Node(op, "positions", "memory"),
                "classes": c.Node(c.Dense(3), "context"),
            },
            loss="cross_entropy",
            training=SHORT,
            learning=ADAPT,
            seed=3,
        )
        x = {
            "query": self.rng.normal(size=(2, 3, 4)),
            "memory": self.rng.normal(size=(2, 5, 6)),
        }
        labels = np.array([[0, 2, 1], [1, 1, 0]])
        before = net.nodes["context"].params["key"].copy()
        net.train_batch(x, labels, seed=7)
        self.assertFalse(np.array_equal(before, net.nodes["context"].params["key"]))
        self.assertEqual(net.predict(x, mode="one_pass").shape, (2, 3, 3))

    def test_attention_dropout_and_cpu_learning(self):
        x = np.random.default_rng(3).normal(size=(4, 3, 4))
        for op in (
            c.SelfAttention(heads=2, dropout=0.25),
            c.TransformerBlock(heads=2, dropout=0.25),
        ):
            net = c.Cadence((3, 4), [op, c.Dense(4)], training=SHORT, learning=ADAPT, seed=5)
            a = net.infer(x, x, seed=7)
            b = net.train_batch(x, x, seed=7)
            assert_allclose(a.energy, b.energy)
            self.assertIsNone(net.layers[0].operation._mask)
            self.assertTrue(np.isfinite(net.predict(x, mode="one_pass")).all())
