"""Regression tests for stage-wise residual branches and structured state transforms."""

import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from torch import nn

    from cadence.torch import (
        CadencePC,
        LocalGraph,
        LocalTransform,
        RMSNorm,
        RotaryEmbedding,
        multi_head_attention,
    )


@unittest.skipIf(torch is None, "requires PyTorch")
class LocalComponentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(94)

    def test_residual_mlp_uses_a_separate_error_at_each_stage(self):
        x = torch.randn(6, 5)
        layers = [nn.Linear(5, 4), nn.Linear(4, 7), nn.Linear(7, 4), nn.Linear(4, 3)]
        first, up, down, head = layers
        y = torch.arange(6) % 3

        def solve(labels, rounds):
            g = LocalGraph()
            parent = g.linear(x, first)
            out = g.residual_mlp(parent, up, down, activation="relu")
            torch.testing.assert_close(out.initial, first(x) + down(up(first(x)).relu()))
            groups = [m.parameters() for m in layers]
            with patch.object(torch.autograd, "grad", side_effect=AssertionError):
                d, _, _, _ = g.solve(labels, head, groups, fixed_rounds=rounds)
            return g, d

        early_graph, early = solve(y, 2)
        self.assertTrue(early[2][0].any())
        # At round two the skip has already moved the input. This changes
        # the hidden prediction, even though its own state has not moved yet.
        hidden = early_graph.states[1]
        self.assertFalse(hidden.q.any())
        torch.testing.assert_close(hidden.error, -hidden.change)
        self.assertTrue(solve(y, 3)[0].states[1].q.any())
        g, d = solve(y, 24)
        _, changed = solve(y.roll(1), 24)
        for a, b in zip(d, changed, strict=True):
            self.assertGreater((a[0] - b[0]).norm().item(), 1e-6)
        parent, hidden, branch, out = g.states
        torch.testing.assert_close(d[1][0], hidden.delta.T @ parent.value / len(y))
        torch.testing.assert_close(d[2][0], branch.error.T @ hidden.value / len(y))
        torch.testing.assert_close(
            parent.q, out.error + hidden.messages[0], atol=1e-6, rtol=1e-5
        )
        self.assertTrue(all(p.grad is None for layer in layers for p in layer.parameters()))

    def test_error_reaches_all_projections_with_optional_rotary(self):
        ids = torch.randint(13, (3, 7))
        token, norm = nn.Embedding(13, 8), RMSNorm(8)
        projections = [nn.Linear(8, 8) for _ in range(3)]
        out, head = nn.Linear(8, 8), nn.Linear(8, 13)
        rotary = RotaryEmbedding(4, 7)
        for rotate in (None, rotary):

            def solve(labels, rotate=rotate):
                g = LocalGraph()
                h = g.embedding(ids, token)
                result = g.residual_attention(h, projections, out, 2, rotary=rotate, norm=norm)
                q, k, v = [p(norm(token(ids))) for p in projections]
                if rotate:
                    q, k = rotate(q), rotate(k)
                mix = multi_head_attention(q, k, v, 2, causal=True)
                torch.testing.assert_close(result.initial, token(ids) + out(mix))
                groups = [p.parameters() for p in [token, *projections, norm, out, head]]
                with patch.object(torch.autograd, "grad", side_effect=AssertionError):
                    directions, _, _, res = g.solve(labels, head, groups, fixed_rounds=32)
                self.assertLess(res.item(), 1e-3)
                return directions

            real, swapped = solve(ids), solve(ids.roll(1, 0))
            for a, b in zip(real, swapped, strict=True):
                self.assertGreater((a[0] - b[0]).norm().item(), 1e-7)

    def test_packed_attention_rotary_causality_and_dropout(self):
        ids = torch.randint(13, (3, 7))
        token = nn.Embedding(13, 8)
        packed, out, head = nn.Linear(8, 24), nn.Linear(8, 8), nn.Linear(8, 13)
        rotary = RotaryEmbedding(4, 7)
        drop = nn.Dropout(0.25)

        def build(tokens):
            g = LocalGraph()
            h = g.embedding(tokens, token)
            a = g.residual_attention(h, packed, out, 2, rotary=rotary, dropout=drop)
            return g, a.initial

        drop.eval()
        _, orig = build(ids)
        other = ids.clone()
        other[:, 4:] = (other[:, 4:] + 1) % 13
        _, changed = build(other)
        torch.testing.assert_close(orig[:, :4], changed[:, :4])
        drop.train()
        g, _ = build(ids)
        branch = g.states[-2]
        mask = branch.mask.clone()
        self.assertTrue((mask == 0).any())
        torch.testing.assert_close(branch.cost(0), out.weight.square().sum() / 0.75**2)
        d, _, _, _ = g.solve(ids, head, [packed.parameters()], fixed_rounds=32)
        torch.testing.assert_close(branch.mask, mask)
        self.assertFalse(branch.delta[mask == 0].any())
        for part in d[0][0].chunk(3):
            self.assertTrue(part.any())

    def test_attention_large_shifts_stay_causal_and_finite(self):
        g = LocalGraph()
        qkv = g.linear(torch.randn(2, 4, 8), nn.Linear(8, 24))
        g.attention(qkv, 2)
        probs = g.states[1]
        probs.scale = torch.tensor(1.0)
        dx = torch.randn_like(qkv.ref) * 100.0
        qkv.value = qkv.initial + dx
        probs.refresh(dx)
        q, k = probs.parts(qkv.value)
        scores = q @ k.transpose(-1, -2) * probs.factor
        mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
        ref = scores.masked_fill(mask, -torch.inf).softmax(-1)
        self.assertTrue(probs.change.isfinite().all())
        torch.testing.assert_close(probs.probs, ref, rtol=1e-4, atol=1e-5)
        self.assertFalse(probs.probs.triu(1).any())

    def test_convolution_messages_and_local_weight_derivative(self):
        x = torch.randn(3, 7, 7, 4, dtype=torch.double)
        first = nn.Linear(4, 4).double()
        conv = nn.Conv2d(4, 6, 3, padding=1, stride=2, groups=2).double()
        head = nn.Linear(4 * 4 * 6, 3).double()
        g = LocalGraph()
        parent = g.linear(x, first)
        c = g.conv2d(parent, conv, "relu")
        final = g.flatten(c)
        expected = conv(first(x).movedim(-1, 1)).movedim(1, -1).relu()
        torch.testing.assert_close(final.initial, expected.flatten(1))
        with patch.object(torch.autograd, "grad", side_effect=AssertionError):
            d, _, _, res = g.solve(
                torch.arange(3), head, [first.parameters(), conv.parameters()], fixed_rounds=24
            )
        self.assertLess(res.item(), 1e-3)
        self.assertTrue(d[0][0].any())
        # Independent reference restricted to just the convolution and its pointwise gate.
        val = parent.value.clone().requires_grad_()
        z = conv(val.movedim(-1, 1)).movedim(1, -1).relu()
        dx, dw, db = torch.autograd.grad(
            (z * c.error.clone()).sum(), (val, conv.weight, conv.bias)
        )
        torch.testing.assert_close(c.messages[0], dx)
        torch.testing.assert_close(d[1][0], dw / len(x))
        torch.testing.assert_close(d[1][1], db / len(x))

    def test_validation(self):
        g = LocalGraph()
        parent = g.linear(torch.randn(2, 5, 8), nn.Linear(8, 8))
        with self.assertRaises(ValueError):
            g.attention(parent, 2)
        with self.assertRaises(ValueError):
            g.residual_mlp(parent, nn.Linear(8, 4), nn.Linear(4, 5))
        with self.assertRaises(ValueError):
            g.residual_attention(parent, nn.Linear(8, 20), nn.Linear(8, 8), 2)
        with self.assertRaises(ValueError):
            g.conv2d(parent, nn.Conv2d(8, 8, 3))
        with self.assertRaises(ValueError):
            g.linear(parent, nn.Linear(8, 8), gain=LocalTransform(4))

    def test_nonsymmetric_transform_uses_transpose_for_messages(self):
        v = LocalTransform(3, structure="full").double()
        v.delta[0, 1], v.delta[2, 0] = 0.2, -0.1
        inv = torch.linalg.inv(v.latent().matrix())
        x = torch.randn(5, 3).double()
        first, head = nn.Linear(3, 3).double(), nn.Linear(3, 2).double()
        labels = torch.arange(5) % 2
        g = LocalGraph()
        h = g.linear(x, first, gain=v)
        torch.testing.assert_close(h.initial, first(x) @ inv)
        d, grads, _, _ = g.solve(labels, head, [first.parameters()], fixed_rounds=1)
        signal = nn.functional.one_hot(labels, 2) - head(h.initial).softmax(-1)
        expected = ((signal @ head.weight) @ inv.T).detach()
        torch.testing.assert_close(h.q, expected)
        torch.testing.assert_close(h.value, h.initial + h.scale * (expected @ inv))
        torch.testing.assert_close(d[0][0], expected.T @ x / len(x))
        torch.testing.assert_close(grads[0][1][0], h.value.T @ expected / len(x))
        self.assertAlmostEqual(
            float(h.scale), 0.2**2 / (head.weight.detach() @ inv.T).square().sum().item()
        )

    def test_structured_transforms_update_share_and_round_trip(self):
        class Predictor:
            def groups(self):
                return [first.parameters(), second.parameters(), head.parameters()]

            def transfer_pairs(self):
                return ()

        first, second, head = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 3)
        x = torch.randn(12, 4)
        y = torch.arange(12) % 3
        for options in (
            {},
            {"structure": "block", "block_size": 2},
            {"structure": "full"},
            {"structure": "full", "rank": 2},
            {"structure": "full", "rank": "auto"},
        ):
            with self.subTest(options=options):
                v = LocalTransform(4, radius=0.05, **options)
                trainer = CadencePC(Predictor(), gain_lr=0.3)
                torch.testing.assert_close(v(x), x)
                for _ in range(3):
                    graph = LocalGraph()
                    a = graph.linear(x, first, gain=v)
                    b = graph.linear(a, second, gain=v)
                    d, grads, _, res = graph.solve(y, head, trainer.groups, fixed_rounds=24)
                    self.assertLess(res.item(), 1e-3)
                    self.assertEqual(len(grads), 1)
                    expected = v.gradients(
                        torch.cat((a.value, b.value)), torch.cat((a.error, b.error)), len(y)
                    )
                    torch.testing.assert_close(grads[0][1], expected)
                    trainer.update(d, grads)
                    self.assertGreater(float(v.latent().norm()), 0)
                    self.assertLessEqual(float(v.latent().norm()), 0.050001)
                    mat = v.latent().matrix()
                    torch.testing.assert_close(v(x) @ mat, x)
                    torch.testing.assert_close(v.inverse().apply(x, transpose=True) @ mat.T, x)
                    if v.mask is not None:
                        self.assertFalse(v.delta[~v.mask].any())
                copy = LocalTransform(4, radius=0.05, **options)
                copy.load_state_dict(v.state_dict())
                torch.testing.assert_close(copy(x), v(x))
                self.assertFalse(list(v.parameters()))

    def test_transform_handles_positionless_embeddings_and_residuals(self):
        ids = torch.randint(7, (2, 6))
        token, up, down, head = (
            nn.Embedding(7, 4),
            nn.Linear(4, 8),
            nn.Linear(8, 4),
            nn.Linear(4, 7),
        )
        v = LocalTransform(8, structure="full")
        v.delta[2, 3] = 0.15
        g = LocalGraph()
        h = g.embedding(ids, token)
        z = g.residual_mlp(h, up, down, activation="relu", hidden_gain=v)
        torch.testing.assert_close(z.initial, token(ids) + down(v(up(token(ids)).relu())))
        d, grads, _, res = g.solve(ids.roll(1, 1), head, [token.parameters()], fixed_rounds=32)
        self.assertLess(res.item(), 1e-3)
        self.assertTrue(d[0][0].any())
        self.assertTrue(grads[0][1][0].any())

    def test_grouped_switch_preserves_prediction_and_changes_feature_rule(self):
        ids = torch.randint(13, (3, 6))
        token = nn.Embedding(13, 8)
        rotary = RotaryEmbedding(4, 6)
        norm1, norm2 = RMSNorm(8), nn.LayerNorm(8)
        packed, out, up, down, head = (
            nn.Linear(8, 24),
            nn.Linear(8, 8),
            nn.Linear(8, 16),
            nn.Linear(16, 8),
            nn.Linear(8, 13),
        )
        transform = LocalTransform(8, structure="full")
        transform.delta[0, 1] = 0.2

        def solve(grouped, labels):
            g = LocalGraph()
            h = g.embedding(ids, token)
            h = g.residual_attention(
                h, packed, out, 2, rotary=rotary, norm=norm1, grouped=grouped
            )
            h = g.residual_mlp(
                h, up, down, activation="relu", norm=norm2, grouped=grouped, gain=transform
            )
            groups = [m.parameters() for m in (packed, up, down, norm1)]
            d, vs, _, r = g.solve(labels, head, groups, fixed_rounds=32)
            self.assertLess(r.item(), 1e-3)
            self.assertEqual(len(vs), 1)
            return h.initial, d

        ref, old = solve(True, ids)
        pred, new = solve(False, ids)
        torch.testing.assert_close(pred, ref)
        _, changed_old = solve(True, ids.roll(1, 0))
        _, changed_new = solve(False, ids.roll(1, 0))
        for i in (0, 1):
            torch.testing.assert_close(old[i][0], changed_old[i][0])
            self.assertTrue((new[i][0] - changed_new[i][0]).any())

    def test_convolution_with_gain_and_adaptive_rounds(self):
        x = torch.randn(4, 5, 5, 3)
        y = torch.arange(4)
        g = LocalGraph()
        v = LocalTransform(4, structure="block", block_size=2)
        conv = nn.Conv2d(3, 4, 3)
        a = g.conv2d(x, conv, "relu", gain=v)
        g.flatten(a)
        head = nn.Linear(36, 4)
        d, vs, rounds, res = g.solve(y, head, [conv.parameters()])
        self.assertGreaterEqual(rounds, 2)
        self.assertLessEqual(res.item(), 1e-3)
        self.assertTrue(d[0][0].any())
        self.assertTrue(vs[0][1][0].any())

    def test_effective_precision_uses_transformed_weight_and_activation(self):
        from cadence.torch import precision_ratios

        v = LocalTransform(8, structure="full")
        v.delta[0, 2] = 0.3
        first, up, head = nn.Linear(4, 8), nn.Linear(8, 4), nn.Linear(4, 2)
        g = LocalGraph()
        a = g.linear(torch.randn(5, 4), first, gain=v)
        b = g.linear(a, up, "gelu")
        g.solve(torch.arange(5) % 2, head, [first.parameters(), up.parameters()])
        weight = up.weight @ torch.linalg.inv(v.latent().matrix()).T
        expected = weight.square().sum()
        torch.testing.assert_close(b.cost(0), expected * 1.13**2)
        torch.testing.assert_close(b.ratios[0], 0.2**2 / (expected * 1.13**2))
        ratios = precision_ratios([[up]], [v])
        torch.testing.assert_close(ratios[0], 0.2**2 / expected.clamp_min(1))
