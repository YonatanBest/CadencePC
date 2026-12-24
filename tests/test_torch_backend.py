"""Check native tensor execution against the NumPy reference and actual CUDA when available."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from cadence import (
    LIF,
    LSTM,
    RNN,
    BatchNorm,
    Cadence,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    InferenceConfig,
    LearningConfig,
    MaxPool2D,
    Node,
    Share,
    TransferConfig,
    TransformerBlock,
)

try:
    import torch
except ImportError:
    torch = None

CUDA = torch is not None and torch.cuda.is_available()
DEVICES = ("cpu", "cuda") if CUDA else ("cpu",)
SHORT = InferenceConfig(steps=5, init="forward", step_size=0.04, momentum=0.2)
ADAPT = LearningConfig(
    adaptive_w_lr=True, adaptive_v_lr=True, adaptive_controls=True, clip_norm=1.0
)


def classifier(**options):
    return Cadence(
        4,
        [Dense(8, activation="relu", structure="diagonal"), Dense(3, use_v=False)],
        loss="cross_entropy",
        learning=ADAPT,
        transfer=TransferConfig(enabled=True, rate=1),
        training=InferenceConfig(
            steps=12,
            init="forward",
            adaptive_t=True,
            check_every=1,
            tolerance=0.01,
            min_steps=2,
            step_size=0.08,
            momentum=0.4,
        ),
        seed=42,
        **options,
    )


@unittest.skipIf(torch is None, "PyTorch is optional")
class TorchBackendTests(unittest.TestCase):
    def test_backend_selection_and_cuda_unavailable(self):
        self.assertEqual(classifier().backend, "numpy")
        self.assertEqual(classifier(backend="torch").device.type, "cpu")
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                classifier(device="cuda")
        with self.assertRaises(ValueError):
            classifier(device="cuda", backend="numpy")
        with self.assertRaises(ValueError):
            classifier(device="cpu", cuda_graphs=True)

    def test_adaptive_classification_updates_and_prediction(self):
        x = np.random.default_rng(33).normal(size=(7, 4))
        y = np.arange(7) % 3
        for device in DEVICES:
            with self.subTest(device=device):
                ref = classifier()
                net = classifier(device=device, dtype=torch.float64)
                self.assertEqual(net.parameter_count, ref.parameter_count)
                for _ in range(3):
                    expected, actual = ref.train_batch(x, y), net.train_batch(x, y)
                    for tensor in (
                        *actual.states,
                        *actual.errors,
                        *actual.deltas,
                        actual.steps,
                        actual.energy,
                        actual.example_energies,
                    ):
                        self.assertEqual(tensor.device, net.device)
                        self.assertFalse(tensor.requires_grad)
                    np.testing.assert_array_equal(actual.steps.cpu(), expected.steps)
                    np.testing.assert_allclose(actual.energy.cpu(), expected.energy, atol=1e-10)
                    for a, b in zip(net.layers, ref.layers, strict=True):
                        np.testing.assert_allclose(a.W.cpu(), b.W, atol=1e-10)
                    np.testing.assert_allclose(
                        net.layers[0].V.cpu(), ref.layers[0].V, atol=1e-10
                    )
                np.testing.assert_allclose(net.predict(x).cpu(), ref.predict(x), atol=1e-9)
                self.assertEqual(net.layers[0].current_transfer_rate, 1)
                with self.assertRaises(ValueError):
                    net.train_batch(x, y + 3)
                self.assertEqual(net.batches_trained, 3)

    def test_latent_transfer_growth_and_consolidation(self):
        x = np.random.default_rng(3).normal(size=(5, 4))
        y = np.ones((5, 2))
        for device in DEVICES:
            for settings in (
                {},
                {"structure": "block", "block_size": 3},
                {"rank": 2},
                {"rank": "auto"},
            ):
                with self.subTest(device=device, settings=settings):
                    args = dict(
                        input_dim=4,
                        layers=[Dense(8, bias=False, **settings), Dense(2)],
                        training=SHORT,
                        transfer=TransferConfig(enabled=True, adaptive=True),
                        seed=4,
                    )
                    net = Cadence(**args, device=device, dtype="float64")
                    ref = Cadence(**args)
                    net.train_batch(x, y)
                    ref.train_batch(x, y)
                    before = net.equilibrium(x)
                    np.testing.assert_allclose(before.cpu(), ref.equilibrium(x), atol=1e-8)
                    self.assertEqual(net.layers[0].rank, ref.layers[0].rank)
                    net.grow(1, 10)
                    torch.testing.assert_close(net.equilibrium(x), before)
                    net.consolidate()
                    torch.testing.assert_close(net.predict(x, mode="one_pass"), before)
                    net.train_batch(x, y)

    def test_convolution_normalization_pooling(self):
        x = np.random.default_rng(3).normal(size=(5, 6, 6, 1))
        y = np.arange(len(x)) % 3
        args = dict(
            input_dim=(6, 6, 1),
            layers=[
                Conv2D(2, padding="same", use_v=False),
                BatchNorm(),
                MaxPool2D(2),
                Flatten(),
                Dense(3, use_v=False),
            ],
            seed=5,
            training=SHORT,
            loss="cross_entropy",
            learning=ADAPT,
        )
        ref = Cadence(**args)
        expected = ref.train_batch(x, y)
        for device in DEVICES:
            with self.subTest(device=device):
                model = Cadence(**args, device=device, dtype="float64")
                actual = model.train_batch(x, y)
                np.testing.assert_allclose(actual.energy.cpu(), expected.energy, atol=1e-9)
                np.testing.assert_allclose(
                    model.equilibrium(x).cpu(), ref.equilibrium(x), atol=1e-8
                )
                self.assertEqual(model.layers[1].operation.running_mean.device, model.device)

    def test_shared_graph_and_partial_targets(self):
        for device in DEVICES:
            net = Cadence(
                inputs={"x": 4},
                nodes={
                    "hidden": Node(Dense(4), "x"),
                    "last": Node(Share("hidden"), "hidden"),
                    "out": Node(Dense(2), "last"),
                },
                training=SHORT,
                device=device,
                seed=6,
            )
            self.assertIs(net.nodes["hidden"], net.nodes["last"])
            net.train_batch({"x": np.eye(4)}, {"last": np.ones((4, 4))})
            self.assertEqual(net.equilibrium(np.eye(4)).shape, (4, 2))

    def test_sequence_and_dropout(self):
        for device in DEVICES:
            for op in (RNN(4), LSTM(4), TransformerBlock(heads=2, dropout=0.1), LIF()):
                with self.subTest(device=device, op=op):
                    net = Cadence(
                        (3, 4),
                        [Dropout(0.1), op, Flatten(), Dense(2, use_v=False)],
                        training=SHORT,
                        device=device,
                        seed=9,
                    )
                    x = torch.randn(5, 3, 4, device=device)
                    y = torch.ones(5, 2, device=device)
                    with torch.inference_mode():
                        first = net.infer(x, y, seed=92)
                    second = net.train_batch(x, y, seed=92)
                    torch.testing.assert_close(first.energy, second.energy)
                    self.assertTrue(net.equilibrium(x).isfinite().all())

    @unittest.skipUnless(CUDA, "Requires CUDA")
    def test_replay_refreshes_parameters_and_keeps_snapshots(self):
        model = classifier(device="cuda", cuda_graphs=True)
        eager = classifier(device="cuda")
        x = torch.arange(24, device="cuda").reshape(6, 4) / 24
        y = torch.arange(6, device="cuda") % 3
        initial = model.infer(x, y)
        saved = initial.output.clone(), initial.energy.clone()
        for size in (6, 6, 2, 6):
            x = x.flip(0)
            a = model.train_batch(x[:size], y[:size])
            b = eager.train_batch(x[:size], y[:size])
            torch.testing.assert_close(a.energy, b.energy)
            torch.testing.assert_close(a.steps, b.steps)
            torch.testing.assert_close(model.equilibrium(x), eager.equilibrium(x))
        torch.testing.assert_close(initial.output, saved[0])
        torch.testing.assert_close(initial.energy, saved[1])
        checkpoint = deepcopy(model)
        checkpoint.grow(1, 12)
        torch.testing.assert_close(checkpoint.equilibrium(x), model.equilibrium(x))
        checkpoint.train_batch(x, y)
        self.assertEqual(model.widths, (4, 8, 3))
