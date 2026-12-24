"""Public imports, NumPy operators, and optional node-local automatic differentiation."""

import importlib
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import cadence
from cadence import (
    LIF,
    LSTM,
    RNN,
    Cadence,
    Embedding,
    InferenceConfig,
    Layer,
    LayerNorm,
    LearningConfig,
    MaxPool2D,
    SelfAttention,
    TransformerBlock,
)
from cadence.core.energy import example_energies, mean_energy

ADAPT = LearningConfig(adaptive_w_lr=True, adaptive_v_lr=True)
SHORT = InferenceConfig(steps=2, step_size=0.03, momentum=0)


class PackageTests(unittest.TestCase):
    def test_original_module_imports_are_identical(self):
        for group, names in (
            ("core", ("config", "model", "learning", "inference", "graph")),
            ("mechanisms", ("latent", "transfer")),
        ):
            for name in names:
                self.assertIs(
                    importlib.import_module(f"cadence.{name}"),
                    importlib.import_module(f"cadence.{group}.{name}"),
                )
        self.assertIs(cadence.operations.Conv2D, cadence.layers.Conv2D)
        self.assertIs(cadence.operations.Operation, cadence.core.Operation)
        self.assertIs(cadence.layers.Layer, cadence.Layer)
        self.assertIs(cadence.transfer.fold, cadence.mechanisms.consolidation.fold)
        x = np.arange(12).reshape(2, 2, 3)
        assert_allclose(example_energies((x,)).mean(), mean_energy(x, 2))

    def test_pooling_ties_and_odd_border(self):
        op = MaxPool2D(2)
        x = np.array([[[4, 4, 1, 3, 7], [2, 1, 9, 1, 8], [6, 8, 3, 2, 9]]], dtype=float)[
            ..., None
        ]
        pooled = Cadence((3, 5, 1), [op]).predict(x, mode="one_pass")
        assert_array_equal(pooled.ravel(), [4, 9])
        (g,) = op.feedback((x,), {}, np.ones_like(pooled))
        assert_array_equal(g[0, :, :, 0], [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            Cadence(5, [op])

    def test_embedding_accumulates_repeated_tokens(self):
        net = Cadence(3, [Embedding(5, 2)], seed=4)
        x = np.array([[3, 3, 1], [3, 1, 4]])
        table = net.layers[0].params["table"]
        before = table.copy()
        y = before[x] + 1
        assert_allclose(net.predict(x), before[x])
        net.train_batch(x, y)
        counts = np.bincount(x.ravel(), minlength=5)
        assert_allclose(table, before + 0.02 * counts[:, None] / len(x))
        for bad in (-1, 1.5, 5):
            with self.assertRaisesRegex(ValueError, "token IDs"):
                net.predict([[bad, 0, 0]])
        with self.assertRaisesRegex(ValueError, "fixed graph inputs"):
            Cadence(3, [Layer(3), Embedding(5, 2)])

    def test_normalization_and_adaptive_training(self):
        op = LayerNorm()
        rng = np.random.default_rng(3)
        x = rng.normal(size=(2, 3, 4))
        params = op.initialize(rng, (3, 4))
        params["scale"] = rng.normal(size=4)
        delta, dx = rng.normal(size=(2, *x.shape))
        (grad,) = op.feedback((x,), params, delta)
        step = 1e-6

        def score(value):
            return np.sum(op.forward((value,), params) * delta)

        self.assertAlmostEqual(
            (score(x + step * dx) - score(x - step * dx)) / (2 * step),
            np.sum(grad * dx),
            places=6,
        )
        net = Cadence((3, 4), [op], learning=ADAPT)
        net.train_batch(x, np.zeros_like(x))
        stats = net.layers[0].stats
        self.assertLess(stats.energy_after, stats.energy_before)

    def test_lif_leak_reset_and_surrogate(self):
        op = LIF(threshold=1.0, decay=0.5)
        x = np.array([[[0.8], [0.7], [0.4], [0.85]]])
        pred = Cadence((4, 1), [op]).predict(x)
        assert_array_equal(pred.ravel(), [0, 1, 0, 1])
        (grad,) = op.feedback((x,), {}, np.ones_like(x))
        self.assertTrue(np.all(np.isfinite(grad)))
        self.assertGreater(grad.min(), 0)
        with self.assertRaises(ValueError):
            Cadence((4, 1), [LIF(decay=2.0)])

    def test_optional_torch_failure_is_local(self):
        with patch.dict("sys.modules", {"torch": None}):
            net = Cadence((3, 2), [RNN(4)])
            with self.assertRaisesRegex(ImportError, "optional PyTorch"):
                net.predict(np.zeros((1, 3, 2)))
            self.assertEqual(Cadence(2, [Layer(1)]).predict([[1, 2]]).shape, (1, 1))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install the torch extra")
class TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def test_node_local_derivatives_match_finite_differences(self):
        rng = np.random.default_rng(32)
        for op in (
            RNN(3),
            LSTM(3, return_sequences=False),
            SelfAttention(heads=2),
            TransformerBlock(heads=2, causal=True, ff_dim=5),
        ):
            with self.subTest(op=op):
                x = rng.normal(size=(2, 3, 4))
                params = op.initialize(rng, x.shape[1:])
                delta = rng.normal(size=(len(x), *op.output_shape(x.shape[1:])))
                direction = {k: rng.normal(size=v.shape) for k, v in params.items()}
                dx = rng.normal(size=x.shape)
                eps = 1e-6

                def predict(step, op=op, x=x, params=params, direction=direction):
                    trial = {k: v + step * direction[k] for k, v in params.items()}
                    return op.forward((x,), trial)

                numerical = (predict(eps) - predict(-eps)) / (2 * eps)
                actual = op.parameter_response((x,), params, direction)
                assert_allclose(actual, numerical, atol=1e-7)
                grads = op.parameter_gradients((x,), params, delta)
                self.assertAlmostEqual(
                    np.sum(delta * numerical),
                    sum(np.sum(grads[k] * direction[k]) for k in grads),
                    places=6,
                )
                high = op.forward((x + eps * dx,), params)
                low = op.forward((x - eps * dx,), params)
                (feedback,) = op.feedback((x,), params, delta)
                self.assertAlmostEqual(
                    np.sum((high - low) * delta) / (2 * eps), np.sum(feedback * dx), places=6
                )

    def test_attention_mask_and_mixed_training(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(2, 4, 4))
        for op in (SelfAttention(heads=2, causal=True), TransformerBlock(heads=2, causal=True)):
            net = Cadence((4, 4), [op], seed=2)
            altered = x.copy()
            altered[:, 2:] *= 2
            assert_allclose(
                net.equilibrium(x)[:, :2], net.equilibrium(altered)[:, :2], atol=1e-12
            )
        net = Cadence(
            4,
            [
                Embedding(8, 4),
                TransformerBlock(heads=2),
                RNN(4),
                LSTM(3, return_sequences=False),
                Layer(2),
            ],
            training=SHORT,
            learning=ADAPT,
            seed=6,
        )
        tokens = rng.integers(0, 8, size=(2, 4))
        before = net.layers[1].params["query"].copy()
        net.train_batch(tokens, np.eye(2))
        self.assertFalse(np.array_equal(net.layers[1].params["query"], before))
        self.assertEqual(net.predict(tokens, mode="one_pass").shape, (2, 2))
        for node in net.layers:
            self.assertLessEqual(node.stats.energy_after, node.stats.energy_before)

    def test_recurrent_state_parents_and_shape_guards(self):
        x = np.ones((2, 3, 2))
        h = np.zeros((2, 4))
        for op, states in ((RNN(4), (h,)), (LSTM(4), (h, h))):
            params = op.initialize(np.random.default_rng(1), x.shape[1:])
            assert_allclose(op.forward((x, *states), params), op.forward((x,), params))
            self.assertEqual(
                len(op.feedback((x, *states), params, np.ones((2, 3, 4)))), 1 + len(states)
            )
        with self.assertRaises(ValueError):
            Cadence((3, 4), [SelfAttention(heads=3)])
        with self.assertRaises(ValueError):
            Cadence(3, [LSTM(4)])
