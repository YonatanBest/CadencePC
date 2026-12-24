"""End-to-end checks of a stack of ordinary dense layers."""

import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from cadence import (
    Cadence,
    ConsolidationConfig,
    InferenceConfig,
    Layer,
    LearningConfig,
    TransferConfig,
)

ADAPT = LearningConfig(adaptive_w_lr=True, adaptive_v_lr=True)
PAIR = TransferConfig(enabled=True, adaptive=True)


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(99)
        self.x = rng.normal(size=(12, 3))
        self.y = np.eye(2)[rng.integers(0, 2, 12)]
        self.specs = [Layer(8, rank="auto"), Layer(6, use_v=False), Layer(2)]

    def model(self, **options):
        return Cadence(3, self.specs, seed=13, **options)

    def test_dimensions_bias_and_reusable_specs(self):
        a, b = self.model(), self.model()
        self.assertEqual(a.widths, (3, 8, 6, 2))
        self.assertEqual(a.layers[0].W.shape, (3, 8))
        self.assertEqual(a.layers[0].rank, 0)
        self.assertIsNone(a.layers[1].V)
        self.assertEqual(a.layers[1].parameter_count, 8 * 6 + 6)
        self.assertEqual(a.parameter_count, 32 + 54 + 14 + 4)
        for u, v in zip(a.layers, b.layers, strict=True):
            assert_array_equal(u.W, v.W)
            self.assertFalse(np.shares_memory(u.W, v.W))
        self.assertEqual(a.layers[-1].activation, "linear")

    def test_one_pass_never_touches_v(self):
        net = self.model()
        net.train_batch(self.x, self.y)
        a, b, c = net.layers
        expected = np.tanh(np.tanh(self.x @ a.W + a.b) @ b.W + b.b) @ c.W + c.b
        with patch.object(type(a.latent), "apply", side_effect=AssertionError):
            assert_allclose(net.predict(self.x, mode="one_pass"), expected)

    def test_free_output_first_step_and_frozen_weights(self):
        net = self.model(transfer=PAIR)
        net.train_batch(self.x, self.y)
        frozen = deepcopy(net)
        start = net.infer(self.x, config=InferenceConfig(steps=0))
        step = net.infer(self.x, config=InferenceConfig(steps=1, step_size=0.01))
        assert_array_equal(step.states[0], self.x)
        for i, layer in enumerate(net.layers):
            v = layer.V if layer.V is not None else np.eye(layer.spec.units)
            gradient = start.errors[i] @ v.T
            if i < len(net.layers) - 1:
                gradient -= start.deltas[i + 1] @ net.layers[i + 1].W.T
            assert_allclose(
                step.states[i + 1], start.states[i + 1] - 0.01 * gradient, atol=1e-14
            )
        self.assertGreater(np.linalg.norm(step.output - start.output), 0)
        net.predict(self.x, mode="multi_pass")
        for u, v in zip(net.layers, frozen.layers, strict=True):
            assert_array_equal(u.W, v.W)
            assert_array_equal(u.b, v.b)
            self.assertEqual(u.stats, v.stats)
            if u.V is not None:
                assert_array_equal(u.V, v.V)

    def test_clamps_and_initializations(self):
        net = self.model()
        for init in ("forward", "random", "zeros"):
            cfg = InferenceConfig(steps=0, init=init)
            a = net.infer(self.x, self.y, config=cfg, seed=7)
            b = net.infer(self.x, config=cfg, seed=7)
            for za, zb in zip(a.states[:-1], b.states[:-1], strict=True):
                assert_array_equal(za, zb)
            if init == "zeros":
                assert_array_equal(a.states[1], 0)
            end = net.infer(self.x, self.y, config=replace(cfg, steps=6), seed=7)
            assert_array_equal(end.states[0], self.x)
            assert_array_equal(end.output, self.y)
            assert_array_equal(end.steps, 6)

    def test_independent_phase_starts_and_clamps(self):
        net = self.model(
            training=InferenceConfig(steps=0, init="zeros"),
            post_training=InferenceConfig(steps=0, init="forward"),
            prediction=InferenceConfig(steps=0, init="random"),
        )
        train = net.train_batch(self.x, self.y)
        assert_array_equal(train.states[1], 0)
        assert_array_equal(train.output, self.y)

        expected = net.layers[0].forward(self.x)
        post = net.train_batch(self.x, self.y, phase="post_training")
        assert_allclose(post.states[1], expected)
        assert_array_equal(post.output, self.y)
        one = net.predict(self.x, mode="one_pass")
        assert_allclose(net.transfer_batch(self.x).output, one)
        self.assertFalse(np.allclose(net.predict(self.x, seed=3), one))
        net.post_training = replace(net.post_training, init="zeros")
        assert_array_equal(net.transfer_batch(self.x).output, 0)
        self.assertEqual(net.prediction.init, "random")
        self.assertEqual(net.training.init, "zeros")

    def test_post_training_fit_uses_its_own_solver(self):
        net = self.model(
            training=InferenceConfig(steps=1, init="random"),
            post_training=InferenceConfig(steps=5, init="forward"),
        )
        ref = deepcopy(net)
        expected = ref.train_batch(self.x, self.y, config=net.post_training)
        history = net.fit(self.x, self.y, phase="post_training", shuffle=False)
        assert_allclose(history, [expected.energy[-1]])
        for node, trained in zip(net.layers, ref.layers, strict=True):
            assert_allclose(node.W, trained.W)
        self.assertEqual(net.batches_trained, 1)
        with self.assertRaises(ValueError):
            net.train_batch(self.x, self.y, phase="prediction")

    def test_post_training_seed_override_and_rng_isolation(self):
        cfg = InferenceConfig(steps=0, init="random")
        net = self.model(training=cfg, prediction=cfg, post_training=cfg)
        ref = deepcopy(net)
        first = net.transfer_batch(self.x, seed=7)
        second = net.transfer_batch(self.x, seed=7)
        assert_array_equal(first.output, second.output)
        net.transfer_batch(self.x)
        net.infer(self.x, self.y, phase="post_training")
        assert_array_equal(net.predict(self.x), ref.predict(self.x))
        assert_array_equal(
            net.infer(self.x, self.y).states[1], ref.infer(self.x, self.y).states[1]
        )
        override = replace(cfg, init="zeros")
        assert_array_equal(net.transfer_batch(self.x, config=override).output, 0)
        self.assertEqual(net.post_training.init, "random")

    def test_default_transfer_inherits_initial_prediction_config(self):
        cfg = InferenceConfig(init="zeros", steps=0)
        net = self.model(prediction=cfg)
        self.assertEqual(net.post_training, cfg)
        net.prediction = replace(cfg, init="forward")
        assert_array_equal(net.transfer_batch(self.x).output, 0)

    def test_adaptive_t_preserves_order_and_excludes_finished_rows(self):
        cfg = InferenceConfig(steps=120, adaptive_t=True, check_every=1, tolerance=0.01)
        net = Cadence(3, [Layer(6, bias=False), Layer(2, bias=False)], prediction=cfg, seed=6)
        net.train_batch(self.x, self.y)
        x = self.x.copy()
        x[[2, 7]] = 0
        batch = net.infer(x)
        self.assertGreater(np.ptp(batch.steps), 0)
        assert_array_equal(batch.steps[[2, 7]], 0)
        for i, row in enumerate(x):
            single = net.infer(row[None, :])
            self.assertEqual(single.steps[0], batch.steps[i])
            assert_allclose(single.output[0], batch.output[i], atol=1e-12)
        self.assertAlmostEqual(batch.energy[-1], batch.example_energies.mean())
        self.assertTrue(np.all(np.diff(batch.energy) <= 1e-13))
        assert_allclose(batch.output, net.predict(x, mode="multi_pass"))

    def test_adaptive_clamped_plateau_and_minimum_steps(self):
        net = Cadence(
            3,
            [Layer(5, use_v=False), Layer(2, use_v=False)],
            training=InferenceConfig(
                steps=80,
                init="forward",
                adaptive_t=True,
                min_steps=4,
                check_every=1,
                patience=2,
                tolerance=0.0001,
                momentum=0,
            ),
            seed=11,
        )
        net.layers[-1].W.fill(0)
        result = net.train_batch(self.x, self.y)
        assert_array_equal(result.steps, 4)
        assert_array_equal(result.output, self.y)
        self.assertGreater(result.energy[-1], 0)

    def test_w_only_and_direct_solution(self):
        net = Cadence(
            3,
            [Layer(5, use_v=False), Layer(2, use_v=False)],
            seed=2,
            prediction=InferenceConfig(adaptive_t=True),
            learning=ADAPT,
            transfer=PAIR,
        )
        before = net.layers[0].W.copy()
        net.train_batch(self.x, self.y)
        self.assertFalse(np.array_equal(before, net.layers[0].W))
        assert_array_equal(net.infer(self.x).steps, 0)
        assert_allclose(net.predict(self.x), net.predict(self.x, mode="one_pass"))
        for layer in net.layers:
            self.assertIsNone(layer.latent)
            self.assertEqual(layer.current_v_lr, 0)
            self.assertEqual(layer.current_transfer_rate, 0)
        net.consolidate()
        assert_allclose(net.equilibrium(self.x), net.predict(self.x))

    def test_no_hidden_layer_and_large_step_restart(self):
        net = Cadence(3, [Layer(2)], seed=2)
        out = net.train_batch(self.x, self.y)
        assert_array_equal(out.steps, 0)
        result = net.infer(self.x, config=InferenceConfig(steps=120, step_size=10.0))
        self.assertTrue(np.all(np.diff(result.energy) <= 1e-14))
        assert_allclose(result.output, net.equilibrium(self.x), atol=1e-8)

    def test_schedule_and_partial_fold(self):
        a = self.model(consolidation=ConsolidationConfig(every=2, fraction=0.5), transfer=PAIR)
        b = self.model(transfer=PAIR)
        for i in range(4):
            a.train_batch(self.x, self.y)
            b.train_batch(self.x, self.y)
            if i % 2:
                b.consolidate(0.5)
            assert_allclose(
                a.predict(self.x, mode="one_pass"), b.predict(self.x, mode="one_pass")
            )
            assert_allclose(a.equilibrium(self.x), b.equilibrium(self.x))
        self.assertEqual(a.batches_trained, 4)

    def test_adaptive_fold_uses_each_post_transfer_proposal(self):
        schedule = ConsolidationConfig(every=2, fraction=0.1, adaptive=True)
        net = self.model(consolidation=schedule, transfer=PAIR, learning=ADAPT)
        reference = self.model(transfer=PAIR, learning=ADAPT)
        for i in range(2):
            net.train_batch(self.x, self.y)
            reference.train_batch(self.x, self.y)
            if i == 0:
                for layer in net.layers:
                    self.assertEqual(layer.stats.last_consolidation_fraction, 0)
        hidden, readout, output = reference.layers
        for index, a, v in (
            (0, readout.W, hidden.V),
            (2, np.vstack((output.W, output.b)).T, output.V.T),
        ):
            relative = np.linalg.norm(np.linalg.solve(v, a) - a) / (
                np.linalg.norm(a) + ADAPT.epsilon
            )
            expected = schedule.fraction * ADAPT.tau / (ADAPT.tau + relative)
            self.assertGreater(expected, 0)
            self.assertLess(expected, schedule.fraction)
            self.assertAlmostEqual(
                net.layers[index].stats.last_consolidation_fraction, expected
            )
            reference.consolidate(expected, indices=[index])
        assert_allclose(net.equilibrium(self.x), reference.equilibrium(self.x))
        for actual, ref in zip(net.layers, reference.layers, strict=True):
            assert_allclose(actual.W, ref.W)
            if ref.V is not None:
                assert_allclose(actual.V, ref.V, atol=1e-14)
        before = net.equilibrium(self.x)
        net.consolidate()
        assert_allclose(net.predict(self.x, mode="one_pass"), before, atol=1e-12)
        self.assertEqual(net.layers[0].stats.last_consolidation_fraction, 1)

    def test_adaptive_fold_zero_proposal_and_validation(self):
        with self.assertRaisesRegex(TypeError, "adaptive"):
            ConsolidationConfig(adaptive="off")
        net = Cadence(
            3,
            [Layer(2)],
            learning=LearningConfig(w_lr=0, v_lr=0),
            consolidation=ConsolidationConfig(every=1, fraction=0.2, adaptive=True),
        )
        net.layers[0].W.fill(0)
        net.train_batch(self.x, self.y)
        self.assertEqual(net.layers[0].stats.last_consolidation_fraction, 0.2)
        assert_array_equal(net.layers[0].W, 0)

    def test_fit_last_batch_and_rng_isolation(self):
        a, b = self.model(), self.model()
        a.predict(self.x, config=InferenceConfig(init="random"))
        history = a.fit(self.x, self.y, epochs=2, batch_size=5)
        self.assertEqual(len(history), 2)
        self.assertEqual(a.batches_trained, 6)
        self.assertEqual(history, b.fit(self.x, self.y, epochs=2, batch_size=5))

    def test_parity_learning(self):
        rng = np.random.default_rng(5)
        x = rng.choice([-1.0, 1.0], (1024, 3))
        y = np.eye(2)[(x > 0).sum(1) % 2]
        net = Cadence(
            3,
            [Layer(16, rank="auto"), Layer(12, use_v=False), Layer(2)],
            learning=ADAPT,
            transfer=PAIR,
            seed=1,
        )
        energy = net.fit(x, y, epochs=5)
        self.assertLess(energy[-1], energy[0])
        self.assertGreater(np.mean(net.predict(x).argmax(1) == y.argmax(1)), 0.85)

    def test_bad_config_and_data(self):
        for options in (
            {"units": 0},
            {"units": 3, "rank": 4},
            {"units": 5, "radius": 1},
            {"units": 4, "rank": "auto", "use_v": False},
        ):
            with self.assertRaises(ValueError):
                Layer(**options)
        with self.assertRaises(ValueError):
            Cadence(3, [Layer(2, activation="relu")])
        with self.assertRaises(ValueError):
            InferenceConfig(steps=1, min_steps=2)
        with self.assertRaises(ValueError):
            self.model().train_batch(self.x, self.y[:-1])
        with self.assertRaises(ValueError):
            self.model().predict(self.x * float("inf"))
        with self.assertRaises(ValueError):
            self.model().predict(self.x, mode="unknown")
        with self.assertRaises(ValueError):
            self.model().train_batch(self.x, None)
