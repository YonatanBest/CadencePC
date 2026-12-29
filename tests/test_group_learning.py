"""Group boundaries, cached forward values and reusable transformer branches."""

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
        CausalSelfAttention,
        FeedForward,
        LocalGraph,
        LocalTransform,
        ResidualGroup,
        RMSNorm,
        RotaryEmbedding,
        TransformerBlock,
    )


@unittest.skipIf(torch is None, "requires PyTorch")
class GroupLearningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(514)

    def assert_local_rule(self, branch, x):
        # Independent VJP of exactly one residual contribution with identical masks.
        branch.double()
        x = x.double()
        rng = torch.random.get_rng_state()
        expected = branch(x)
        error = torch.randn_like(expected)
        params = tuple(branch.parameters())
        reference = torch.autograd.grad(expected, params, error)
        branch.requires_grad_(False)
        for derivative in ("analytical", "local_autograd"):
            torch.random.set_rng_state(rng)
            group = ResidualGroup(learning_rule="prediction_error", derivative=derivative)
            with torch.inference_mode():
                if derivative == "analytical":
                    with patch.object(torch.autograd, "grad", side_effect=AssertionError):
                        value = group.predict(branch, x)
                        actual = dict(group.updates(error))
                else:
                    value = group.predict(branch, x)
                    actual = dict(group.updates(error))
            torch.testing.assert_close(value, expected)
            self.assertEqual(set(actual), set(params))
            for p, ref in zip(params, reference, strict=True):
                torch.testing.assert_close(actual[p], ref, atol=1e-10, rtol=1e-9)
                self.assertIsNone(p.grad)
                self.assertFalse(p.requires_grad)

    def test_feedforward_rules_with_masks_and_norms(self):
        for name in ("linear", "relu", "gelu", "tanh", "sigmoid", "silu", "swish"):
            with self.subTest(name=name):
                m = FeedForward(
                    nn.Linear(7, 13, bias=False),
                    nn.Linear(13, 5),
                    activation=name,
                    norm=nn.LayerNorm(7),
                    dropout=nn.Dropout(0.25),
                )
                self.assert_local_rule(m, torch.randn(6, 7))

    def test_attention_rules_with_nonstandard_widths_and_rotations(self):
        for packed in (False, True):
            for rotate in (False, True):
                with self.subTest(packed=packed, rotate=rotate):
                    qkv = (
                        nn.Linear(10, 36)
                        if packed
                        else [nn.Linear(10, 12, bias=False) for _ in range(3)]
                    )
                    m = CausalSelfAttention(
                        qkv,
                        nn.Linear(12, 10),
                        3,
                        rotary=RotaryEmbedding(4, 9) if rotate else None,
                        norm=RMSNorm(10),
                        dropout=nn.Dropout(0.2),
                    )
                    self.assert_local_rule(m, torch.randn(4, 7, 10))

    def test_custom_predictor_is_an_isolated_single_forward(self):
        conv = nn.Conv2d(2, 3, 3, padding=1)
        custom = nn.Sequential(
            conv, nn.SiLU(), nn.Dropout(0.25), nn.Flatten(), nn.Linear(75, 6)
        )
        x = torch.randn(4, 2, 5, 5, requires_grad=True)
        y = torch.arange(4)
        head = nn.Linear(6, 4)
        rng = torch.random.get_rng_state()
        group = ResidualGroup(learning_rule="prediction_error", derivative="local_autograd")
        calls = []
        handle = conv.register_forward_hook(lambda *_: calls.append(1))
        with torch.inference_mode():
            prediction = group.predict(custom, x)
            graph = LocalGraph()
            state = graph.residual_group(group, prediction)
            d, _, _, _ = graph.solve(y, head, [custom.parameters()], fixed_rounds=24)
        handle.remove()
        self.assertEqual(len(calls), 1)
        self.assertFalse(prediction.requires_grad)
        self.assertIsNone(x.grad)
        torch.random.set_rng_state(rng)
        ref = custom(x)
        torch.testing.assert_close(ref, prediction)
        directions = torch.autograd.grad(
            ref, tuple(custom.parameters()), state.error.clone() / len(x)
        )
        torch.testing.assert_close(d[0], directions)
        self.assertTrue(all(p.grad is None for p in custom.parameters()))
        self.assertTrue(all(p.requires_grad for p in custom.parameters()))

    def test_custom_analytical_predictor_and_shared_parameters(self):
        class Scale(nn.Module):
            def __init__(self):
                super().__init__()
                self.factor = nn.Parameter(torch.randn(5))

            def forward(self, x):
                return x * self.factor

            def local_prediction(self, x):
                return self(x), lambda error: [(self.factor, (x * error).sum(0))]

        x = torch.randn(3, 5)
        s = Scale()
        head = nn.Linear(5, 3)
        for derivative in ("analytical", "local_autograd"):
            group = ResidualGroup(learning_rule="prediction_error", derivative=derivative)
            pred = group.predict(s, x) + group.predict(s, x * 2)
            g = LocalGraph()
            h = g.residual_group(group, pred)
            d, _, _, _ = g.solve(torch.arange(3), head, [s.parameters()])
            torch.testing.assert_close(d[0][0], (3 * x * h.error).mean(0))

    def test_group_error_does_not_flow_across_the_input_boundary(self):
        source = nn.Linear(4, 7)
        branch = nn.Sequential(nn.Linear(7, 11), nn.Tanh(), nn.Linear(11, 7))
        head = nn.Linear(7, 3)
        g = LocalGraph()
        h = g.linear(torch.randn(6, 4), source)
        out = g.residual_branch(h, branch)
        self.assertEqual(len(g.states), 2)
        d, _, _, _ = g.solve(
            torch.arange(6) % 3,
            head,
            [source.parameters(), branch.parameters()],
            fixed_rounds=1,
        )
        self.assertFalse(d[0][0].any())
        self.assertTrue(d[1][0].any())
        torch.testing.assert_close(out.messages[0], out.error)
        pointer = weakref.ref(out)
        del out, g
        self.assertIsNone(pointer())

    def test_rule_selection_supervises_only_the_requested_projections(self):
        ids = torch.randint(19, (4, 7))
        token = nn.Embedding(19, 12)
        head = nn.Linear(12, 19)
        block = TransformerBlock(
            12,
            3,
            hidden_width=23,
            packed=False,
            normalization=None,
            rotary=RotaryEmbedding(4, 7),
            activation="relu",
        )

        def solve(attn, mlp, labels):
            g = LocalGraph()
            x = g.embedding(ids, token)
            h = block.add_to(g, x, attention_rule=attn, mlp_rule=mlp)
            self.assertEqual(len(g.states), 3)
            torch.testing.assert_close(h.initial, block(token(ids)))
            with patch.object(torch.autograd, "grad", side_effect=AssertionError):
                d, _, _, _ = g.solve(labels, head, [block.parameters()], fixed_rounds=24)
            return dict(zip(block.parameters(), d[0], strict=True))

        for attn, mlp in [
            ("oja", "oja"),
            ("prediction_error", "oja"),
            ("oja", "prediction_error"),
            ("prediction_error", "prediction_error"),
            ("frozen", "frozen"),
        ]:
            a = solve(attn, mlp, ids)
            b = solve(attn, mlp, ids.roll(1, 0))
            for layer in [*block.attention.qkv, block.mlp.up]:
                rule = mlp if layer is block.mlp.up else attn
                diff = (a[layer.weight] - b[layer.weight]).norm().item()
                self.assertEqual(diff > 1e-8, rule == "prediction_error")
                self.assertEqual(bool(a[layer.weight].any()), rule != "frozen")
            for layer in (block.attention.out, block.mlp.down):
                self.assertTrue(a[layer.weight].any())

    def test_stack_causality_and_structured_v(self):
        token, head = nn.Embedding(19, 12), nn.Linear(12, 19)
        ids = torch.randint(19, (4, 7))
        first = TransformerBlock(
            12,
            3,
            rotary=RotaryEmbedding(4, 12),
            attention_gain=LocalTransform(12, structure="full"),
            mlp_gain=LocalTransform(12),
        )
        first.attention_gain.delta[1, 5] = 0.25
        second = TransformerBlock(12, 3, normalization="layer", bias=False, packed=False)
        alt = ids.clone()
        alt[:, 4:] = (ids[:, 4:] + 1) % 19
        expected = second(first(token(ids)))
        torch.testing.assert_close(expected[:, :4], second(first(token(alt)))[:, :4])
        for rule in ("stagewise", "prediction_error"):
            g = LocalGraph()
            h = g.embedding(ids, token)
            h = first.add_to(g, h)
            h = second.add_to(g, h, attention_rule=rule, mlp_rule=rule)
            torch.testing.assert_close(expected, h.initial)
            d, vs, _, res = g.solve(
                ids.roll(1, 1), head, [first.parameters(), second.parameters()], fixed_rounds=40
            )
            self.assertEqual(len(vs), 2)
            self.assertTrue(all(ds[0].any() for _, ds in vs))
            self.assertTrue(d[0][0].any())
            self.assertTrue(d[1][0].any())
            self.assertLess(res.item(), 1e-3)

    def test_existing_projections_match_a_grouped_block(self):
        token, head = nn.Embedding(19, 12), nn.Linear(12, 19)
        ids = torch.randint(19, (4, 7))
        block = TransformerBlock(
            12,
            3,
            packed=False,
            rotary=RotaryEmbedding(4, 7),
            mlp_gain=LocalTransform(12),
            dropout=0.2,
        )
        a, m = block.attention, block.mlp
        rng = torch.random.get_rng_state()

        def solve(use_block):
            torch.random.set_rng_state(rng)
            graph = LocalGraph()
            h = graph.embedding(ids, token)
            if use_block:
                h = block.add_to(graph, h)
            else:
                opts = dict(
                    grouped=True, learning_rule="prediction_error", derivative="local_autograd"
                )
                h = graph.residual_attention(
                    h,
                    a.qkv,
                    a.out,
                    a.heads,
                    rotary=a.rotary,
                    norm=a.norm,
                    dropout=a.dropout,
                    **opts,
                )
                h = graph.residual_mlp(
                    h, m.up, m.down, norm=m.norm, dropout=m.dropout, gain=block.mlp_gain, **opts
                )
            self.assertEqual(len(graph.states), 3)
            groups = [token.parameters(), block.parameters(), head.parameters()]
            d, vs, _, _ = graph.solve(ids.roll(1, 1), head, groups, fixed_rounds=24)
            return h.initial, d, vs[0][1]

        torch.testing.assert_close(solve(True), solve(False))

    def test_trainer_updates_a_decoder_and_saves_v(self):
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.token = nn.Embedding(19, 12)
                self.block = TransformerBlock(
                    12,
                    3,
                    rotary=RotaryEmbedding(4, 8),
                    dropout=0.1,
                    attention_gain=LocalTransform(12),
                )
                self.head = nn.Linear(12, 19)
                self.requires_grad_(False)

            def groups(self):
                return [self.parameters()]

            def transfer_pairs(self):
                return ()

            def local_directions(self, x, y):
                g = LocalGraph()
                h = g.embedding(x, self.token)
                self.block.add_to(g, h, derivative="local_autograd")
                return g.solve(y, self.head, self.groups(), fixed_rounds=24)

            def forward(self, x):
                return self.head(self.block(self.token(x)))

        model = Decoder()
        trainer = CadencePC(model)
        ids = torch.randint(19, (4, 8))
        weights = (
            model.block.attention.qkv.weight,
            model.block.mlp.up.weight,
            model.block.attention_gain.delta,
        )
        for _ in range(2):
            before = [w.clone() for w in weights]
            _, residual = trainer.step(ids, ids.roll(1, 1))
            self.assertTrue(torch.isfinite(residual))
            for w, initial in zip(weights, before, strict=True):
                self.assertFalse(torch.equal(w, initial))
            self.assertTrue(all(p.grad is None for p in model.parameters()))
        restored = Decoder()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(model.eval()(ids), restored.eval()(ids))

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            TransformerBlock(12, 3, mlp_gain=LocalTransform(8))
        with self.assertRaises(ValueError):
            TransformerBlock(12, 3).add_to(LocalGraph(), None, mlp_rule="invalid")
        with self.assertRaises(ValueError):
            ResidualGroup(learning_rule="invalid")
        with self.assertRaises(ValueError):
            ResidualGroup(derivative="local_autograd")
        group = ResidualGroup(learning_rule="prediction_error")
        with self.assertRaises(TypeError):
            group.predict(nn.Linear(4, 4), torch.randn(2, 4))
        with self.assertRaises(ValueError):
            group.project(torch.randn(2, 4), nn.Linear(4, 4))
        g = LocalGraph()
        h = g.linear(torch.randn(2, 4), nn.Linear(4, 4))
        with self.assertRaises(ValueError):
            g.residual_branch(h, nn.Linear(4, 3))
        with self.assertRaises(ValueError):
            g.residual_mlp(
                h, nn.Linear(4, 8), nn.Linear(8, 4), learning_rule="prediction_error"
            )
