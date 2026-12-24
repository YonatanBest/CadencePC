"""Native optimizer updates, state ownership and comparisons with torch.optim."""

import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from cadence import (
    SGD,
    Adagrad,
    Adam,
    AdamW,
    Cadence,
    ConsolidationConfig,
    Dense,
    InferenceConfig,
    LearningConfig,
    Node,
    RMSprop,
    Share,
    TransferConfig,
)

try:
    import torch
except ImportError:
    torch = None


SHORT = InferenceConfig(steps=3, step_size=0.05, init="forward")
OPTIMIZERS = (
    SGD(lr=0.03),
    SGD(lr=0.03, momentum=0.8),
    SGD(lr=0.03, momentum=0.85, nesterov=True, weight_decay=0.002),
    Adagrad(lr=0.01, weight_decay=0.001),
    RMSprop(lr=0.005, alpha=0.9, momentum=0.6),
    Adam(lr=0.01, betas=(0.8, 0.99), weight_decay=0.005),
    AdamW(lr=0.01, weight_decay=0.1),
)


def classifier(optimizer, **kwargs):
    return Cadence(
        4,
        [Dense(7, structure="block", block_size=3), Dense(3, use_v=False)],
        optimizer=optimizer,
        training=SHORT,
        loss="cross_entropy",
        transfer=TransferConfig(enabled=True, adaptive=True, lambda_max=0.1),
        consolidation=ConsolidationConfig(every=2, adaptive=True),
        seed=19,
        **kwargs,
    )


class OptimizerTests(unittest.TestCase):
    def test_invalid_options(self):
        for make in (
            lambda: SGD(lr=-0.1),
            lambda: SGD(momentum=1),
            lambda: SGD(nesterov=True),
            lambda: Adam(betas=(1, 0.9)),
            lambda: Adam(eps=0),
            lambda: AdamW(weight_decay=-1),
            lambda: Adagrad(v_lr=float("nan")),
            lambda: RMSprop(alpha=-0.1),
            lambda: RMSprop(eps=float("inf")),
        ):
            with self.assertRaises(ValueError):
                make()
        with self.assertRaisesRegex(TypeError, "optimizer"):
            classifier(object())

    def test_plain_sgd_reproduces_legacy_updates_and_respects_v_rate(self):
        for design in ({}, {"structure": "diagonal"}, {"rank": 2}, {"rank": "auto"}):
            layers = [Dense(7, **design), Dense(3, use_v=False)]
            net = Cadence(4, layers, optimizer=SGD(0.02, v_lr=0.1), training=SHORT, seed=5)
            old = Cadence(4, layers, training=SHORT, seed=5)
            for _ in range(3):
                for model in (net, old):
                    model.train_batch(np.eye(4), np.ones((4, 3)))
                for a, b in zip(net.layers, old.layers, strict=True):
                    assert_allclose(a.W, b.W, atol=1e-13)
                    if a.V is not None:
                        assert_allclose(a.V, b.V, atol=1e-13)
        frozen = Cadence(4, [Dense(3)], optimizer=Adam(v_lr=0.0))
        frozen.train_batch(np.eye(4), np.ones((4, 3)))
        assert_array_equal(frozen.layers[0].V, np.eye(3))

    def test_shared_gradient_and_fit_history_are_model_local(self):
        settings = SGD(0.1, momentum=0.5)
        net = Cadence(
            inputs={"x": 1},
            nodes={
                "a": Node(Dense(1, bias=False, use_v=False), "x"),
                "b": Node(Share("a"), "x"),
            },
            optimizer=settings,
        )
        layer = net.nodes["a"]
        layer.W.fill(0)
        x = np.ones((3, 1))
        y = {"a": x, "b": 2 * x}
        other = deepcopy(net)
        net.fit(x, y, epochs=2, batch_size=3)
        # First step +0.3. The second gradient sums to 2.4 plus 1.5 momentum.
        assert_allclose(layer.W, [[0.69]])
        other.train_batch(x, y)
        assert_allclose(other.nodes["a"].W, [[0.3]])
        self.assertEqual(layer.optimizer_state["W"][0], 2)
        self.assertIs(net.nodes["b"], layer)

    def test_retries_and_failed_batches_do_not_advance_moments(self):
        net = Cadence(
            1,
            [Dense(1)],
            optimizer=SGD(3, momentum=0.1, v_lr=0),
            learning=LearningConfig(adaptive_v_lr=True),
        )
        layer = net.layers[0]
        layer.W.fill(0)
        x = np.ones((4, 1))
        net.train_batch(x, x)
        self.assertEqual(layer.stats.halvings, 2)
        self.assertEqual(layer.optimizer_state["W"][0], 1)
        before = deepcopy(layer.optimizer_state["W"][1][0])
        layer.learning = replace(layer.learning, w_lr=1e20)
        net.train_batch(x, x)
        self.assertEqual(layer.stats.rejected_updates, 1)
        layer.learning = replace(layer.learning, w_lr=0.01)
        with patch("cadence.model.transfer", side_effect=FloatingPointError):
            with self.assertRaises(FloatingPointError):
                net.train_batch(x, x)
        self.assertEqual(layer.optimizer_state["W"][0], 1)
        assert_array_equal(layer.optimizer_state["W"][1][0], before)

    def test_fit_growth_and_manual_fold(self):
        x, y = np.eye(4), np.arange(4) % 3
        for opt in OPTIMIZERS:
            with self.subTest(optimizer=opt):
                net = classifier(opt)
                self.assertTrue(np.isfinite(net.fit(x, y, epochs=2, batch_size=3)).all())
                expected = net.equilibrium(x)
                state = net.layers[0].optimizer_state
                net.consolidate()
                self.assertIs(state, net.layers[0].optimizer_state)
                assert_allclose(net.predict(x, mode="one_pass"), expected, atol=1e-12)
                net.grow(1, 9)
                self.assertFalse(net.layers[0].optimizer_state)
                net.train_batch(x, y)
                self.assertTrue(np.isfinite(net.equilibrium(x)).all())

    def test_switch_preserves_weights_overrides_and_schedule(self):
        net = Cadence(
            4,
            [Dense(5), Dense(3, learning=LearningConfig(w_lr=0.05), use_v=False)],
            optimizer=Adam(),
            learning=LearningConfig(w_lr=0.04, v_lr=0.03),
            training=SHORT,
            consolidation=ConsolidationConfig(every=2, fraction=0.25),
        )
        x, y = np.eye(4), np.ones((4, 3))
        net.train_batch(x, y)
        before = net.equilibrium(x)
        net.optimizer = SGD(0.02, momentum=0.9, v_lr=0.01)
        self.assertTrue(all(not layer.optimizer_state for layer in net.layers))
        assert_allclose(net.equilibrium(x), before)
        net.train_batch(x, y)
        hidden, out = net.layers
        self.assertEqual(hidden.stats.last_consolidation_fraction, 0.25)
        self.assertEqual((hidden.current_w_lr, hidden.current_v_lr), (0.02, 0.01))
        self.assertEqual(out.current_w_lr, 0.05)
        net.optimizer = None
        self.assertEqual((hidden.learning.w_lr, hidden.learning.v_lr), (0.04, 0.03))
        self.assertEqual(net.batches_trained, 2)


@unittest.skipIf(torch is None, "PyTorch is optional")
class TorchOptimizerTests(unittest.TestCase):
    def test_adam_latent_coordinates_and_growth(self):
        x, y = np.eye(4), np.ones((4, 3))
        for design in ({}, {"structure": "diagonal"}, {"rank": 2}, {"rank": "auto"}):
            with self.subTest(design=design):
                layers = [Dense(8, **design), Dense(3)]
                settings = dict(optimizer=Adam(v_lr=0.002), training=SHORT, seed=42)
                a = Cadence(4, layers, **settings)
                b = Cadence(4, layers, device="cpu", dtype="float64", **settings)
                for i in range(5):
                    if i == 2:
                        for net in (a, b):
                            net.grow(1, 11)
                        # Growth uses each backend's random generator.
                        b.layers[0].W[:, 8:].copy_(torch.from_numpy(a.layers[0].W[:, 8:]))
                    for net in (a, b):
                        net.train_batch(x, y)
                    assert_allclose(a.layers[0].V, b.layers[0].V.numpy(), atol=1e-10)
                    assert_allclose(a.equilibrium(x), b.equilibrium(x).numpy(), atol=1e-10)

    def test_native_optimizers_match_torch_over_multiple_batches(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for opt in OPTIMIZERS:
            for device in devices:
                with self.subTest(optimizer=opt, device=device):
                    cpu = classifier(opt)
                    net = classifier(opt, device=device, dtype="float64")
                    ref = classifier(None, device=device, dtype="float64")
                    options = asdict(opt)
                    options.pop("v_lr")
                    external = getattr(torch.optim, type(opt).__name__)(
                        ref.parameters(), **options
                    )
                    for i, size in enumerate((4, 3, 4, 1)):
                        x = np.eye(4)[:size]
                        y = (np.arange(size) + i) % 3
                        cpu.train_batch(x, y)
                        net.train_batch(x, y)
                        external.zero_grad(set_to_none=True)
                        trace = ref.local_backward(x, y)
                        external.step()
                        ref.finish_optimizer_step(trace)
                        for p, q in zip(net.parameters(), ref.parameters(), strict=True):
                            torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-9)
                        for a, b in zip(cpu.layers, ref.layers, strict=True):
                            assert_allclose(a.W, b.W.cpu().numpy(), atol=1e-10, rtol=1e-9)
                            assert_allclose(a.b, b.b.cpu().numpy(), atol=1e-10, rtol=1e-9)
                            if a.V is not None:
                                assert_allclose(a.V, b.V.cpu().numpy(), atol=1e-10, rtol=1e-9)
