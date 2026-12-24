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
    ConsolidationConfig,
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

    def test_adam_uses_the_gradient_of_energy_at_fixed_relaxed_states(self):
        for device in DEVICES:
            with self.subTest(device=device):
                model = Cadence(
                    4,
                    [Dense(8, activation="relu", use_v=False), Dense(3, use_v=False)],
                    loss="cross_entropy",
                    training=SHORT,
                    device=device,
                    dtype="float64",
                    cuda_graphs=device == "cuda",
                    seed=42,
                )
                params = model.parameters()
                reference = [p.clone().requires_grad_() for p in params]
                adam = torch.optim.Adam(params, lr=0.001)
                expected = torch.optim.Adam(reference, lr=0.001)
                for size in (6, 6, 2):
                    x = torch.arange(4 * size, device=device, dtype=model.dtype).reshape(-1, 4)
                    x = x / 10 - 1
                    y = torch.arange(size, device=device) % 3
                    adam.zero_grad(set_to_none=True)
                    expected.zero_grad(set_to_none=True)
                    trace = model.local_backward(x, y)
                    self.assertTrue((trace.steps == SHORT.steps).all())
                    z = trace.states[1]
                    self.assertFalse(z.requires_grad)
                    w1, b1, w2, b2 = reference
                    hidden = torch.relu(x @ w1 + b1)
                    loss = torch.nn.functional.cross_entropy(z @ w2 + b2, y)
                    energy = (hidden - z).square().sum() / (2 * size) + loss
                    torch.testing.assert_close(energy, trace.energy[-1])
                    energy.backward()
                    for p, ref in zip(params, reference, strict=True):
                        torch.testing.assert_close(p, ref)
                        torch.testing.assert_close(p.grad, ref.grad)
                    adam.step()
                    expected.step()
                    for p, ref in zip(params, reference, strict=True):
                        torch.testing.assert_close(p, ref)

    def test_local_gradients_accumulate_once_per_use_of_shared_weights(self):
        model = Cadence(
            inputs={"x": 4},
            nodes={
                "h": Node(Dense(4, activation="linear", use_v=False), "x"),
                "output": Node(Share("h"), "h"),
            },
            device="cpu",
            dtype="float64",
            training=SHORT,
            seed=3,
        )
        x, y = np.eye(4), np.ones((4, 4))
        native = deepcopy(model)
        native.train_batch(x, y)
        params = model.parameters()
        self.assertEqual(len(params), 2)
        optimizer = torch.optim.SGD(params, lr=LearningConfig().w_lr)
        model.local_backward(x, y)
        gradients = [p.grad.clone() for p in params]
        model.local_backward(x, y)
        for p, g in zip(params, gradients, strict=True):
            torch.testing.assert_close(p.grad, 2 * g)
        optimizer.zero_grad(set_to_none=True)
        model.local_backward(x, y)
        optimizer.step()
        for p, ref in zip(params, native.parameters(), strict=True):
            torch.testing.assert_close(p, ref)

    def test_external_optimizer_requires_torch_and_unfactorized_maps(self):
        with self.assertRaisesRegex(ValueError, "torch backend"):
            classifier().parameters()
        net = Cadence(4, [Dense(3, rank="auto")], device="cpu")
        with self.assertRaisesRegex(ValueError, "unfactorized"):
            net.parameters()
        with self.assertRaisesRegex(ValueError, "unfactorized"):
            net.local_backward(np.eye(4), np.zeros(4))

    def test_external_optimizer_uses_the_same_transfer_and_fold_schedule(self):
        for structure in ("block", "full"):
            for transfer in (False, True):
                for every in (None, 2):
                    with self.subTest(structure=structure, transfer=transfer, every=every):
                        model = Cadence(
                            4,
                            [
                                Dense(7, structure=structure, block_size=3),
                                Dense(3, use_v=False),
                            ],
                            training=SHORT,
                            loss="cross_entropy",
                            transfer=TransferConfig(enabled=transfer, rate=0.1),
                            consolidation=ConsolidationConfig(every=every, fraction=0.1),
                            learning=LearningConfig(w_lr=0.02, v_lr=0.02),
                            device="cpu",
                            dtype="float64",
                            seed=14,
                        )
                        native = deepcopy(model)
                        params = model.parameters()
                        opt = torch.optim.SGD(params, lr=0.02)
                        for step in range(4):
                            x, y = np.eye(4), (np.arange(4) + step) % 3
                            native.train_batch(x, y)
                            opt.zero_grad(set_to_none=True)
                            trace = model.local_backward(x, y)
                            opt.step()
                            model.finish_optimizer_step(trace)
                            self.assertEqual(model.batches_trained, step + 1)
                            for p, ref in zip(params, native.parameters(), strict=True):
                                torch.testing.assert_close(p, ref)
                            self.assertEqual(
                                model.layers[0].current_transfer_rate, 0.1 if transfer else 0
                            )

    def test_adaptive_consolidation_after_adam_and_adaptive_transfer(self):
        for device in DEVICES:
            for structure in ("block", "full"):
                with self.subTest(device=device, structure=structure):
                    net = Cadence(
                        4,
                        [Dense(7, structure=structure, block_size=3), Dense(3, use_v=False)],
                        training=SHORT,
                        loss="cross_entropy",
                        transfer=TransferConfig(enabled=True, adaptive=True, lambda_max=0.1),
                        consolidation=ConsolidationConfig(every=2, adaptive=True),
                        device=device,
                        dtype="float64",
                        seed=12,
                    )
                    reference = deepcopy(net)
                    reference.consolidation = ConsolidationConfig()
                    optimizers = [torch.optim.Adam(m.parameters()) for m in (net, reference)]
                    x, y = np.eye(4), np.arange(4) % 3
                    for step in range(1, 5):
                        for model, opt in zip((net, reference), optimizers, strict=True):
                            opt.zero_grad(set_to_none=True)
                            trace = model.local_backward(x, y)
                            opt.step()
                            model.finish_optimizer_step(trace)
                        src, dst = reference.layers
                        if step % 2 == 0:
                            w = dst.W
                            delta = torch.linalg.solve(src.V, w) - w
                            ratio = float(delta.norm() / (w.norm() + src.learning.epsilon))
                            tau = src.learning.tau
                            expected = 0.1 * tau / (tau + ratio)
                            self.assertAlmostEqual(
                                net.layers[0].stats.last_consolidation_fraction, expected
                            )
                            self.assertLess(expected * ratio, 0.1 * tau)
                            torch.testing.assert_close(
                                net.equilibrium(x), reference.equilibrium(x)
                            )
                            reference.consolidate(expected)
                        for p, q in zip(net.parameters(), reference.parameters(), strict=True):
                            torch.testing.assert_close(p, q)
                            self.assertEqual(int(optimizers[0].state[p]["step"]), step)

    def test_adam_keeps_v_and_moments_through_manual_and_scheduled_folds(self):
        for device in DEVICES:
            with self.subTest(device=device):
                net = Cadence(
                    4,
                    [Dense(8), Dense(3, use_v=False)],
                    training=SHORT,
                    loss="cross_entropy",
                    transfer=TransferConfig(enabled=True, rate=0.1),
                    consolidation=ConsolidationConfig(every=2, fraction=0.1),
                    device=device,
                    dtype="float64",
                    seed=21,
                )
                x, y = np.eye(4), np.arange(4) % 3
                optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
                d = net.layers[0].latent.correction()
                receiving = net.layers[1].W
                for step in range(1, 5):
                    optimizer.zero_grad(set_to_none=True)
                    trace = net.local_backward(x, y)
                    optimizer.step()
                    moments = optimizer.state[d]["exp_avg"].clone()
                    before = net.equilibrium(x)
                    z = trace.states[1]
                    s = z + z @ d
                    norm = s.square().sum() + net.layers[0].learning.epsilon
                    expected = d - 0.1 * (s.T @ (s @ d)) / norm
                    if step % 2 == 0:
                        expected *= 0.9
                    net.finish_optimizer_step(trace)
                    torch.testing.assert_close(d, expected)
                    torch.testing.assert_close(net.equilibrium(x), before)
                    if step == 2:
                        net.consolidate()
                        torch.testing.assert_close(net.predict(x, mode="one_pass"), before)
                        torch.testing.assert_close(d, torch.zeros_like(d))
                    self.assertIs(net.layers[0].latent.correction(), d)
                    self.assertIs(net.layers[1].W, receiving)
                    self.assertEqual(int(optimizer.state[d]["step"]), step)
                    torch.testing.assert_close(optimizer.state[d]["exp_avg"], moments)
                self.assertGreater(float(d.norm()), 0.0)
                other = deepcopy(net)
                with self.assertRaisesRegex(ValueError, "trace"):
                    other.finish_optimizer_step(trace)

    def test_adam_trains_diagonal_v_and_preserves_optimizer_state(self):
        for device in DEVICES:
            with self.subTest(device=device):
                model = Cadence(
                    4,
                    [
                        Dense(8, activation="relu", structure="diagonal", radius=0.001),
                        Dense(3, use_v=False),
                    ],
                    loss="cross_entropy",
                    training=SHORT,
                    device=device,
                    dtype="float64",
                    cuda_graphs=device == "cuda",
                    seed=42,
                )
                hidden, output = model.layers
                (d,) = hidden.latent.parameters
                params = model.parameters()
                self.assertEqual(sum(p.numel() for p in params), model.parameter_count)
                adam = torch.optim.Adam(params, lr=0.001)
                x = torch.eye(4, device=device, dtype=model.dtype)
                y = torch.arange(4, device=device) % 3
                torch.testing.assert_close(
                    model.equilibrium(x), model.predict(x, mode="one_pass")
                )
                for step in (1, 2, 3):
                    adam.zero_grad(set_to_none=True)
                    trace = model.local_backward(x, y)
                    z = trace.states[1]
                    correction = d.clone().requires_grad_()
                    prediction = torch.relu(x @ hidden.W + hidden.b)
                    residual = z * (1 + correction) - prediction
                    local_energy = residual.square().sum() / (2 * len(x))
                    local_energy.backward()
                    torch.testing.assert_close(d.grad, correction.grad)
                    adam.step()
                    model.project_latents()
                    self.assertIs(hidden.latent.parameters[0], d)
                    self.assertEqual(int(adam.state[d]["step"]), step)
                    self.assertAlmostEqual(float(d.norm()), hidden.spec.radius, places=10)
                    corrected = torch.relu(x @ hidden.W + hidden.b) / (1 + d)
                    torch.testing.assert_close(
                        model.equilibrium(x), corrected @ output.W + output.b
                    )

    def test_external_latent_gradient_for_supervised_readout(self):
        for structure in ("diagonal", "block", "full"):
            with self.subTest(structure=structure):
                model = Cadence(
                    4,
                    [Dense(3, structure=structure, block_size=2)],
                    loss="cross_entropy",
                    device="cpu",
                    dtype="float64",
                    seed=4,
                )
                layer = model.layers[0]
                latent = layer.latent
                (d,) = latent.parameters
                d.copy_(torch.arange(d.numel()).reshape_as(d) / 100)
                model.project_latents()
                x = torch.eye(4, dtype=model.dtype)
                y = torch.arange(4) % 3
                model.local_backward(x, y)
                correction = d.clone().requires_grad_()
                matrix = torch.diag(correction) if latent.diagonal else correction
                if latent.mask is not None:
                    self.assertTrue((d[~latent.mask] == 0).all())
                    matrix = matrix * latent.mask
                v = torch.eye(3, dtype=model.dtype) + matrix
                logits = torch.linalg.solve(v.T, (x @ layer.W + layer.b).T).T
                torch.nn.functional.cross_entropy(logits, y).backward()
                torch.testing.assert_close(d.grad, correction.grad)

    def test_adam_hidden_matrix_gradients_and_block_mask(self):
        for device in DEVICES:
            for structure in ("block", "full"):
                with self.subTest(device=device, structure=structure):
                    model = Cadence(
                        4,
                        [
                            Dense(7, activation="relu", structure=structure, block_size=3),
                            Dense(3, use_v=False),
                        ],
                        loss="cross_entropy",
                        training=SHORT,
                        device=device,
                        dtype="float64",
                        cuda_graphs=device == "cuda",
                        seed=42,
                    )
                    hidden, output = model.layers
                    correction = hidden.latent.correction()
                    # Two 3x3 blocks and one trailing 1x1 block.
                    extra = 19 if structure == "block" else 49
                    self.assertEqual(model.parameter_count, 5 * 7 + 8 * 3 + extra)
                    mask = torch.ones_like(correction, dtype=torch.bool)
                    if structure == "block":
                        ids = torch.arange(7, device=device) // 3
                        mask = ids[:, None] == ids[None, :]
                        torch.testing.assert_close(hidden.latent.mask, mask)
                    adam = torch.optim.Adam(model.parameters(), lr=0.001)
                    x = torch.eye(4, device=device, dtype=model.dtype)
                    y = torch.arange(4, device=device) % 3
                    for step in range(3):
                        adam.zero_grad(set_to_none=True)
                        trace = model.local_backward(x, y)
                        z = trace.states[1]
                        h = torch.relu(x @ hidden.W + hidden.b)
                        d = correction.clone().requires_grad_()
                        residual = z + z @ (d * mask) - h
                        loss = torch.nn.functional.cross_entropy(z @ output.W + output.b, y)
                        energy = residual.square().sum() / (2 * len(x)) + loss
                        torch.testing.assert_close(trace.energy[-1], energy)
                        energy.backward()
                        torch.testing.assert_close(correction.grad, d.grad)
                        adam.step()
                        model.project_latents()
                        self.assertIs(correction, hidden.latent.correction())
                        self.assertFalse(correction[~mask].any())
                        self.assertGreater(float(correction.triu(1).abs().sum()), 0)
                        self.assertEqual(int(adam.state[correction]["step"]), step + 1)
                    if device == "cuda":
                        self.assertEqual(len(model._torch.replays), 1)

    @unittest.skipUnless(CUDA, "Requires CUDA")
    def test_cuda_graph_excludes_supervised_matrix_solve(self):
        model = Cadence(
            3,
            [Dense(4), Dense(3)],
            device="cuda",
            training=SHORT,
            loss="cross_entropy",
            cuda_graphs=True,
            seed=11,
        )
        trace = model.local_backward(np.eye(3), np.arange(3))
        self.assertTrue(trace.energy.isfinite().all())
        self.assertFalse(model._torch.replays)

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
