"""Standalone tests for the optional Cadence PyTorch components."""

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from torch import nn

    from cadence.torch import (
        Activation,
        CadencePC,
        RMSNorm,
        RotaryEmbedding,
        add_positions,
        chain_directions,
        multi_head_attention,
        precision_ratios,
        project_gain,
        relu_change,
        relu_head_directions,
        transfer_gain,
    )


@unittest.skipIf(torch is None, "requires PyTorch")
class ComponentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)

    def test_classifier_with_no_sequence_or_attention(self):
        first = nn.Sequential(nn.Linear(5, 4), Activation("tanh"))
        second = nn.Linear(4, 6)
        readout = nn.Linear(6, 3)
        gains = [torch.ones(4), torch.ones(6)]
        groups = [layer.parameters() for layer in (first, second, readout)]
        directions, gain_grads, rounds, residual = chain_directions(
            torch.randn(8, 5),
            torch.arange(8) % 3,
            predictors=(first, second),
            gains=gains,
            readout=readout,
            groups=groups,
            beta=precision_ratios([(second,), (readout,)], gains),
        )
        self.assertGreaterEqual(rounds, 2)
        self.assertLessEqual(residual.item(), 1e-3)
        self.assertEqual(len(gain_grads), 2)
        for layer, grads in zip((first, second, readout), directions, strict=True):
            for parameter, direction in zip(layer.parameters(), grads, strict=True):
                self.assertEqual(direction.shape, parameter.shape)
                self.assertGreater(direction.norm().item(), 0)
                self.assertIsNone(parameter.grad)

    def test_feedback_advances_one_predictor_per_round(self):
        first, second, readout = nn.Linear(5, 4), nn.Linear(4, 6), nn.Linear(6, 3)
        gains = [torch.ones(4), torch.ones(6)]
        x, y = torch.randn(8, 5), torch.arange(8) % 3
        for cap in (1, 2):
            directions, _, rounds, _ = chain_directions(
                x,
                y,
                predictors=(first, second),
                gains=gains,
                readout=readout,
                groups=[layer.parameters() for layer in (first, second, readout)],
                beta=precision_ratios([(second,), (readout,)], gains),
                cap=cap,
            )
            self.assertEqual(rounds, cap)
            self.assertGreater(directions[1][0].norm().item(), 0)
            self.assertEqual(bool(directions[0][0].any()), cap == 2)

    def test_grouped_learning_updates_weights_and_gains(self):
        class Predictor:
            def __init__(self):
                self.encoder = nn.Linear(5, 4)
                self.hidden = nn.Linear(4, 6)
                self.readout = nn.Linear(6, 3)
                self.gains = (torch.ones(4), torch.ones(6))

            def groups(self):
                for layer in (self.encoder, self.hidden, self.readout):
                    yield tuple(layer.parameters())

            def transfer_pairs(self):
                yield self.gains[0], self.hidden.weight
                yield self.gains[1], self.readout.weight

            def local_directions(self, x, y):
                return relu_head_directions(
                    x,
                    y,
                    encoder=self.encoder,
                    encoder_params=tuple(self.encoder.parameters()),
                    hidden=self.hidden,
                    readout=self.readout,
                    gains=self.gains,
                )

        model = Predictor()
        before = [group[0].detach().clone() for group in model.groups()]
        rounds, residual = CadencePC(model).step(torch.randn(8, 5), torch.arange(8) % 3)
        self.assertGreaterEqual(rounds, 2)
        self.assertLessEqual(residual.item(), 1e-3)
        for old, group in zip(before, model.groups(), strict=True):
            self.assertFalse(torch.equal(old, group[0]))
        for gain in model.gains:
            self.assertAlmostEqual(gain.mean().item(), 1, places=5)
            self.assertGreater((gain - 1).norm().item(), 0)
            self.assertLessEqual((gain - 1).norm().item(), 0.5)

    def test_gain_projection_and_transfer_preserve_effective_linear_map(self):
        gain = torch.ones(4, dtype=torch.double)
        project_gain(gain, torch.tensor([4.0, 2.0, -1.0, 0.0], dtype=torch.double))
        self.assertAlmostEqual(gain.mean().item(), 1)
        self.assertAlmostEqual((gain - 1).norm().item(), 0.5)
        layer = nn.Linear(4, 3).double()
        x = torch.randn(8, 4, dtype=torch.double)
        before = layer(x / gain)
        transfer_gain(gain, layer.weight)
        self.assertLess((gain - 1).norm().item(), 0.5)
        torch.testing.assert_close(layer(x / gain), before)

    def test_rotary_embedding_preserves_norm_within_each_head(self):
        rotate = RotaryEmbedding(8, 12)
        x = torch.randn(2, 12, 16)
        out = rotate(x)
        torch.testing.assert_close(out[:, 0], x[:, 0])
        torch.testing.assert_close(
            out.view(2, 12, 2, 8).norm(dim=-1), x.view(2, 12, 2, 8).norm(dim=-1)
        )
        self.assertFalse(torch.equal(out[:, 2], x[:, 2]))
        with self.assertRaises(ValueError):
            RotaryEmbedding(7, 12)

    def test_attention_backends_and_head_layout(self):
        q, k, v = torch.randn(3, 2, 5, 8, dtype=torch.double)
        explicit = multi_head_attention(q, k, v, 2, causal=True)
        fused = multi_head_attention(q, k, v, 2, causal=True, fused=True)
        torch.testing.assert_close(explicit, fused)
        cross = multi_head_attention(q[:, :2], k, v, 2)
        self.assertEqual(cross.shape, (2, 2, 8))
        with self.assertRaises(ValueError):
            multi_head_attention(q, k, v, 3)

    def test_normalization_and_activation_support_local_jvps(self):
        x = torch.randn(2, 3, 4, dtype=torch.double)
        table = torch.randn(6, 4, dtype=torch.double)
        stage = nn.Sequential(RMSNorm(4), Activation("gelu")).double()
        value, tangent = torch.func.jvp(
            lambda a: stage(add_positions(a, table)), (x,), (torch.ones_like(x),)
        )
        torch.testing.assert_close(value, stage(x + table[:3]))
        self.assertTrue(tangent.isfinite().all())
        self.assertGreater(tangent.norm().item(), 0)
        with self.assertRaises(ValueError):
            add_positions(x, table[:2])

    def test_relu_change_preserves_small_displacements_and_gate_crossings(self):
        base = torch.tensor([1e12, -1.0, 2.0])
        change, active = relu_change(base, torch.tensor([0.01, 4.0, -3.0]))
        torch.testing.assert_close(change, torch.tensor([0.01, 3.0, -2.0]))
        self.assertEqual(active.tolist(), [True, True, False])
