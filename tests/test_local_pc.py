"""Checks for operation boundaries in the optional PyTorch PC trainer."""

import unittest
import weakref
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
        RMSNorm,
        RotaryEmbedding,
        multi_head_attention,
        relu_head_directions,
    )


@unittest.skipIf(torch is None, "requires PyTorch")
class LocalPCTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)

    def test_only_a_detached_activation_is_differentiated(self):
        first, second, head = nn.Linear(3, 4), nn.Linear(4, 4), nn.Linear(4, 2)
        x = torch.randn(6, 3, requires_grad=True)
        y = torch.arange(6) % 2
        layers = (first, second, head)
        original = torch.autograd.grad

        def check(output, point, seed):
            self.assertTrue(point.is_leaf)
            self.assertIsNone(point.grad_fn)
            self.assertNotIsInstance(point, nn.Parameter)
            self.assertIsNot(point, x)
            torch.testing.assert_close(seed, torch.ones_like(point))
            # The only edge is from the activation directly to the fresh leaf.
            ((parent, _),) = output.grad_fn.next_functions
            self.assertIs(parent.variable, point)
            result = original(output, point, seed)
            self.assertFalse(result[0].requires_grad)
            return result

        class Model:
            def groups(self):
                return [tuple(layer.parameters()) for layer in layers]

            def local_directions(self, inputs, labels):
                graph = LocalGraph()
                a = graph.linear(inputs, first, "gelu")
                graph.linear(a, second, "tanh")
                return graph.solve(labels, head, self.groups())

            def transfer_pairs(self):
                return ()

        before = [layer.weight.detach().clone() for layer in layers]
        with (
            patch.object(torch.autograd, "grad", side_effect=check) as calls,
            patch.object(torch.autograd, "backward", side_effect=AssertionError),
            patch.object(torch.Tensor, "backward", side_effect=AssertionError),
            patch.object(torch.func, "vjp", side_effect=AssertionError),
            patch.object(torch.func, "jvp", side_effect=AssertionError),
        ):
            rounds, residual = CadencePC(Model()).step(x, y)
        self.assertGreater(calls.call_count, 0)
        self.assertGreaterEqual(rounds, 2)
        self.assertLessEqual(residual.item(), 1e-3)
        for layer, old in zip(layers, before, strict=True):
            self.assertFalse(torch.equal(layer.weight, old))
            self.assertIsNone(layer.weight.grad)
        self.assertIsNone(x.grad)

    def test_rejects_encoder_with_hidden_trainable_layers(self):
        encoder = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 5))
        with self.assertRaisesRegex(TypeError, "LocalGraph"):
            relu_head_directions(
                torch.randn(6, 3),
                torch.arange(6) % 2,
                encoder=encoder,
                encoder_params=tuple(encoder.parameters()),
                hidden=nn.Linear(5, 3),
                readout=nn.Linear(3, 2),
                gains=(torch.ones(5), torch.ones(3)),
            )

    def test_attention_feedback_cannot_skip_the_probability_state(self):
        x = torch.randn(2, 5, 8)
        labels = torch.randint(11, (2, 5))
        projection = nn.Linear(8, 24)
        readout = nn.Linear(8, 11)
        # The value projection is one edge from the mix. The query and key
        # projections must wait for the attention probabilities to relax.
        for cap in (1, 2, 3):
            graph = LocalGraph()
            qkv = graph.linear(x, projection)
            graph.attention(qkv, 2)
            groups = [projection.parameters(), readout.parameters()]
            directions, _, rounds, _ = graph.solve(labels, readout, groups, cap=cap)
            self.assertEqual(rounds, cap)
            query, key, value = directions[0][0].chunk(3)
            self.assertEqual(bool(value.any()), cap >= 2)
            self.assertEqual(bool(query.any()), cap >= 3)
            self.assertEqual(bool(key.any()), cap >= 3)

    def test_local_attention_respects_causality_and_releases_the_batch(self):
        ids = torch.randint(11, (2, 5))
        token = nn.Embedding(11, 8)
        pos = nn.Parameter(torch.randn(5, 8))
        norm = nn.LayerNorm(8)
        qkv = nn.Linear(8, 24)
        rotate = RotaryEmbedding(4, 5)
        head = nn.Linear(8, 11)
        graph = LocalGraph()
        x = graph.embedding(ids, token, pos)
        projected = graph.linear(graph.norm(x, norm), qkv)
        mixed = graph.attention(projected, 2, rotary=rotate)
        final = graph.add(x, mixed)
        q, k, v = qkv(norm(token(ids) + pos)).chunk(3, -1)
        expected = multi_head_attention(rotate(q), rotate(k), v, 2, causal=True)
        torch.testing.assert_close(final.initial, token(ids) + pos + expected)
        groups = [(token.weight, pos), norm.parameters(), qkv.parameters(), head.parameters()]
        updates, _, _, residual = graph.solve(ids.roll(-1, 1), head, groups)
        self.assertLessEqual(residual.item(), 1e-3)
        for group in updates:
            self.assertGreater(group[0].norm().item(), 0)
        self.assertFalse(mixed.parents[0].q.triu(1).any())
        self.assertTrue(mixed.parents[0].q.tril().any())
        reference = weakref.ref(mixed)
        del graph, x, projected, mixed, final
        self.assertIsNone(reference())

    def test_normalization_messages_match_local_finite_differences(self):
        for layer in (nn.LayerNorm(4).double(), RMSNorm(4).double()):
            graph = LocalGraph()
            parent = graph.linear(torch.randn(5, 3).double(), nn.Linear(3, 4).double())
            state = graph.norm(parent, layer)
            x = parent.initial
            d = torch.randn_like(x)
            state.error = torch.randn_like(x)
            state.feedback()
            eps = 1e-6
            change = (layer(x + eps * d) - layer(x - eps * d)) / (2 * eps)
            torch.testing.assert_close(
                (state.error * change).sum(), (state.messages[0] * d).sum()
            )
