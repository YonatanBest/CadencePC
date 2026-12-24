"""Numerical checks of local learning, compact representations and paired transfer."""

import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from cadence import Cadence, InferenceConfig, Layer, LearningConfig, TransferConfig

DESIGNS = (
    {},
    {"structure": "diagonal"},
    {"structure": "block", "block_size": 3},
    {"rank": 2},
    {"rank": "auto"},
)
ADAPT = LearningConfig(adaptive_w_lr=True, adaptive_v_lr=True)
PAIR = TransferConfig(enabled=True, adaptive=True)


class MechanismTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(32)
        self.x = self.rng.normal(size=(13, 3))
        self.y = self.rng.normal(size=(13, 4))

    def test_fixed_updates_and_layer_overrides(self):
        for activation in ("tanh", "relu", "sigmoid", "linear"):
            net = Cadence(
                3,
                [
                    Layer(
                        6, activation=activation, learning=LearningConfig(w_lr=0.03, v_lr=0.07)
                    ),
                    Layer(4, bias=False, use_v=False),
                ],
                learning=LearningConfig(w_lr=0.01),
                seed=11,
            )
            old = deepcopy(net)
            out = net.train_batch(self.x, self.y)
            a, b = net.layers
            assert_allclose(a.W, old.layers[0].W + 0.03 * self.x.T @ out.deltas[0] / 13)
            assert_allclose(a.b, 0.03 * out.deltas[0].mean(0))
            assert_allclose(
                a.V, np.eye(6) - 0.07 * out.states[1].T @ out.errors[0] / 13, atol=1e-14
            )
            assert_allclose(b.W, old.layers[-1].W + 0.01 * out.states[1].T @ out.deltas[1] / 13)
            self.assertIsNone(b.b)
            self.assertIsNone(b.V)

    def test_analytical_rates_and_bias(self):
        net = Cadence(3, [Layer(6), Layer(4)], learning=ADAPT, seed=5)
        old = deepcopy(net)
        result = net.train_batch(self.x, self.y)
        for i, layer in enumerate(net.layers):
            x, z = result.states[i : i + 2]
            design = np.column_stack((x, np.ones(len(x))))
            w = np.vstack((old.layers[i].W, old.layers[i].b))
            slope = 1 - np.tanh(design @ w) ** 2 if not i else 1
            e = result.errors[i]
            gw = -design.T @ (e * slope) / len(x)
            gv = z.T @ e / len(x)
            hw = -(design @ gw) * slope
            hv = z @ gv
            rw = min(
                0.2 * np.sum(e * hw) / (np.sum(hw * hw) + 1e-12),
                0.02 * np.linalg.norm(w) / (np.linalg.norm(gw) + 1e-12),
            )
            rv = min(
                0.4 * np.sum(e * hv) / (np.sum(hv * hv) + 1e-12),
                0.01 / (np.linalg.norm(gv) + 1e-12),
            )
            assert_allclose([layer.current_w_lr, layer.current_v_lr], [rw, rv])
            assert_allclose(np.vstack((layer.W, layer.b)), w - rw * gw, atol=1e-13)
            assert_allclose(layer.V, np.eye(len(gv)) - rv * gv, atol=1e-13)

    def test_structure_gradients_solvers_and_storage(self):
        for design in DESIGNS:
            with self.subTest(design=design):
                net = Cadence(3, [Layer(7, **design), Layer(4)], seed=2)
                net.train_batch(self.x, self.y)
                layer = net.layers[0]
                op = layer.latent
                z, e = (self.rng.normal(size=(4, 7)) for _ in range(2))
                direction = op.direction(z, e)
                if layer.spec.rank == "auto":
                    expected = z @ (z.T @ e) / len(z)
                else:
                    positive = direction.trial(-1e-6)
                    negative = direction.trial(1e-6)
                    expected = (positive.apply(z) - negative.apply(z)) / 2e-6
                assert_allclose(direction.response, expected, atol=1e-8)
                self.assertAlmostEqual(
                    direction.norm**2, np.sum(e * expected) / len(z), places=7
                )
                for transpose in (False, True):
                    v = layer.V.T if transpose else layer.V
                    assert_allclose(
                        op.solve(z.T, transpose), np.linalg.solve(v, z.T), atol=1e-12
                    )
                    assert_allclose(op.apply(z, transpose), z @ v, atol=1e-12)
                if design:
                    self.assertLess(sum(p.size for p in op.parameters), 49)

    def test_auto_rank_grows_shrinks_and_resets(self):
        net = Cadence(3, [Layer(20, rank="auto", rank_budget=0.4)], seed=1)
        op = net.layers[0].latent
        z = np.eye(20)[:6]
        high = op.direction(z, z).trial(0.06)
        self.assertEqual(high.rank, 4)
        single = op.direction(z[:1], z[:1]).trial(0.01)
        self.assertEqual(single.rank, 1)
        assert_allclose(single.apply(z[:1]), 0.99 * z[:1], atol=1e-12)
        self.assertEqual(single.direction(z[:1], -z[:1]).trial(0.01).rank, 0)
        self.assertEqual(high.scaled(0).rank, 0)

    def test_all_structures_energy_projection_and_growth(self):
        for spec in (*DESIGNS, {"use_v": False}):
            with self.subTest(spec=spec):
                net = Cadence(
                    3,
                    [Layer(8, **spec), Layer(7, **spec), Layer(4, **spec)],
                    learning=ADAPT,
                    seed=3,
                )
                for _ in range(3):
                    old = deepcopy(net)
                    net.train_batch(self.x, self.y)
                    for layer, prev in zip(net.layers, old.layers, strict=True):
                        self.assertLessEqual(
                            layer.stats.energy_after, layer.stats.energy_before
                        )
                        if layer.latent is not None:
                            self.assertLessEqual(np.linalg.norm(layer.V - prev.V), 0.01 + 1e-12)
                            self.assertLessEqual(layer.latent.norm(), 0.5 + 1e-12)
                before = deepcopy(net)
                net.grow(0, 5)
                net.grow(1, 12)
                net.grow(2, 9)
                wider = np.column_stack((self.x, self.x[:, :2]))
                for mode in ("one_pass", "multi_pass"):
                    assert_allclose(
                        net.predict(wider, mode=mode),
                        before.predict(self.x, mode=mode),
                        atol=1e-11,
                    )
                assert_allclose(net.equilibrium(wider), before.equilibrium(self.x), atol=1e-12)
                net.train_batch(wider, self.y)
                self.assertGreater(np.linalg.norm(net.layers[-1].W[7:]), 0)

    def test_paired_transfer_preserves_equilibrium_and_contracts(self):
        for spec in DESIGNS:
            for adaptive in (False, True):
                with self.subTest(spec=spec, adaptive=adaptive):
                    net = Cadence(
                        3,
                        [Layer(8, **spec), Layer(7, use_v=False), Layer(4, **spec)],
                        learning=ADAPT,
                        transfer=replace(PAIR, adaptive=adaptive),
                        seed=5,
                    )
                    net.train_batch(self.x, self.y)
                    before = deepcopy(net)
                    net.transfer_batch(self.x)
                    query = self.rng.normal(size=(9, 3))
                    assert_allclose(
                        net.equilibrium(query), before.equilibrium(query), atol=1e-12
                    )
                    for layer, prev in zip(net.layers, before.layers, strict=True):
                        if layer.latent is None:
                            self.assertEqual(layer.current_transfer_rate, 0)
                            continue
                        self.assertLessEqual(layer.latent.norm(), prev.latent.norm() + 1e-12)
                        ratio = layer.stats.transfer_proposal
                        expected = 0.02 / (0.02 + ratio) if adaptive else 0.1
                        self.assertAlmostEqual(layer.current_transfer_rate, expected)
                    for fraction in (0.25, 1):
                        net.consolidate(fraction)
                        assert_allclose(
                            net.equilibrium(query), before.equilibrium(query), atol=1e-12
                        )
                    assert_allclose(
                        net.predict(query, mode="one_pass"),
                        before.equilibrium(query),
                        atol=1e-12,
                    )

    def test_paired_update_uses_post_task_weights_and_readout_bias(self):
        net = Cadence(3, [Layer(6), Layer(4)], learning=ADAPT, transfer=PAIR, seed=0)
        ref = deepcopy(net)
        for layer in ref.layers:
            layer.transfer = TransferConfig()
        out = ref.train_batch(self.x, self.y)
        net.train_batch(self.x, self.y)
        w, b = ref.layers[1].W, ref.layers[1].b
        for i, layer in enumerate(ref.layers):
            z = out.states[i + 1]
            v = layer.V.T if i else layer.V
            receiver = np.vstack((w, b)).T if i else w
            s = z @ v
            k = (s.T @ (z - s)) / (1e-12 + np.sum(s * s))
            r = np.linalg.norm(k @ receiver) / (np.linalg.norm(receiver) + 1e-12)
            m = np.eye(len(v)) + (0.02 / (0.02 + r)) * k
            assert_allclose(net.layers[i].V, (m @ v).T if i else m @ v, atol=1e-14)
            if i:
                assert_allclose(
                    np.vstack((net.layers[1].W, net.layers[1].b)), (m @ receiver).T, atol=1e-14
                )
            else:
                w = m @ w

    def test_layer_transfer_override_and_selective_fold(self):
        net = Cadence(
            3,
            [Layer(6, transfer=TransferConfig()), Layer(4, bias=False)],
            transfer=PAIR,
            seed=4,
        )
        net.train_batch(self.x, self.y)
        hidden, output = net.layers
        self.assertEqual(hidden.current_transfer_rate, 0)
        self.assertGreater(output.current_transfer_rate, 0)
        initial = net.equilibrium(self.x)
        last_v = output.V
        net.consolidate(indices=[0])
        assert_array_equal(hidden.V, np.eye(6))
        assert_array_equal(output.V, last_v)
        assert_allclose(net.equilibrium(self.x), initial, atol=1e-12)
        net.consolidate(indices=[1])
        assert_allclose(net.predict(self.x, mode="one_pass"), initial, atol=1e-12)

    def test_adaptive_zero_gradient_and_zero_radius(self):
        net = Cadence(3, [Layer(4, radius=0)], learning=ADAPT, transfer=PAIR, seed=3)
        layer = net.layers[0]
        layer.W.fill(0)
        net.train_batch(self.x * 0, self.y * 0)
        self.assertEqual(layer.current_w_lr + layer.current_v_lr, 0.0)
        self.assertEqual(layer.stats.transfer_proposal, 0.0)
        net.train_batch(self.x, self.y)
        self.assertGreater(np.linalg.norm(layer.W), 0.0)
        assert_array_equal(layer.V, np.eye(4))

    def test_transfer_at_zero_prediction_error(self):
        net = Cadence(1, [Layer(1, bias=False)], learning=ADAPT, transfer=PAIR)
        layer = net.layers[0]
        layer.W.fill(0.75)
        layer.latent.parameters[0].fill(-0.25)
        x = np.ones((2, 1))
        result = net.train_batch(x, x)
        self.assertEqual(result.energy[-1], 0)
        self.assertEqual(layer.current_v_lr + layer.current_w_lr, 0)
        self.assertGreater(layer.W.item(), 0.75)
        self.assertGreater(layer.V.item(), 0.75)
        assert_allclose(net.equilibrium(x), x)

    def test_independent_rate_switches_locality_and_progress(self):
        for w, v in ((True, False), (False, True), (True, True)):
            cfg = LearningConfig(adaptive_w_lr=w, adaptive_v_lr=v, adaptive_controls=True)
            net = Cadence(
                3, [Layer(6), Layer(4)], learning=cfg, seed=7, training=InferenceConfig(steps=0)
            )
            other = deepcopy(net)
            other.layers[-1].W *= 50
            net.train_batch(self.x, self.y)
            other.train_batch(self.x, -self.y)
            first = net.layers[0]
            assert_array_equal(first.W, other.layers[0].W)
            assert_array_equal(first.V, other.layers[0].V)
            if not w:
                self.assertEqual(first.current_w_lr, 0.02)
            if not v:
                self.assertEqual(first.current_v_lr, 0.1)
            progress = first.stats.progress
            net.train_batch(self.x, self.y)
            self.assertGreater(progress, 0)
            self.assertAlmostEqual(first.stats.control_scale, 1 + progress)

    def test_retries_rejection_and_batch_rollback(self):
        x = np.ones((4, 1))
        net = Cadence(
            1, [Layer(1)], learning=LearningConfig(w_lr=3, v_lr=0, adaptive_v_lr=True)
        )
        layer = net.layers[0]
        layer.W.fill(0)
        net.train_batch(x, x)
        self.assertEqual(layer.stats.halvings, 2)
        self.assertEqual(layer.current_w_lr, 0.75)
        before = deepcopy(layer)
        layer.learning = replace(layer.learning, w_lr=1e20)
        net.train_batch(x, x)
        self.assertEqual(layer.stats.rejected_updates, 1)
        assert_array_equal(layer.W, before.W)
        assert_array_equal(layer.b, before.b)
        with patch("cadence.model.transfer", side_effect=FloatingPointError):
            with self.assertRaises(FloatingPointError):
                layer.learning = LearningConfig()
                net.train_batch(x, x)
        assert_array_equal(layer.W, before.W)
        self.assertEqual(net.batches_trained, 2)
