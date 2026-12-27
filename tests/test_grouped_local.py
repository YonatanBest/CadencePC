"""Local credit and round-count checks for grouped CadencePC."""

import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from torch import nn

    from cadence.torch import LocalGraph, ResidualGroup


@unittest.skipIf(torch is None, "requires PyTorch")
class GroupedLocalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)
        self.ids = torch.tensor([[0, 1, 2], [1, 2, 0]])
        self.token = nn.Embedding(3, 4)
        self.position = nn.Parameter(torch.randn(3, 4))
        self.norm = nn.LayerNorm(4)
        self.expand = nn.Linear(4, 8)
        self.down = nn.Linear(8, 4)
        self.hidden = nn.Linear(4, 8)
        self.head = nn.Linear(8, 3)

    def build(self):
        group = ResidualGroup()
        x = group.embedding(self.ids, self.token, self.position)
        inputs = group.normalize(x, self.norm)
        wide = group.project(inputs, self.expand)
        x = group.write(x, wide.relu(), self.down)
        graph = LocalGraph()
        a = graph.residual_group(group, x, gain=torch.ones(4))
        graph.linear(a, self.hidden, "relu", torch.ones(8))
        return graph

    def solve(self, labels, **options):
        graph = self.build()
        groups = [
            (self.token.weight, self.position),
            self.norm.parameters(),
            self.expand.parameters(),
            self.down.parameters(),
            self.hidden.parameters(),
            self.head.parameters(),
        ]
        with (
            patch.object(torch.autograd, "grad", side_effect=AssertionError),
            patch.object(torch.autograd, "backward", side_effect=AssertionError),
            patch.object(torch.Tensor, "backward", side_effect=AssertionError),
            patch.object(torch.func, "vjp", side_effect=AssertionError),
            patch.object(torch.func, "jvp", side_effect=AssertionError),
        ):
            directions, gains, count, residual = graph.solve(
                labels, self.head, groups, **options
            )
        self.assertEqual(len(gains), 2)
        self.assertTrue(residual.isfinite())
        return graph, directions, count

    def test_fixed_budget_is_exact_even_with_zero_feedback(self):
        with torch.no_grad():
            self.head.weight.zero_()
        self.assertEqual(self.solve(self.ids)[2], 0)
        self.assertEqual(self.solve(self.ids, fixed_rounds=2)[2], 2)
        for options in ({"fixed_rounds": 0}, {"fixed_rounds": 2, "cap": 3}):
            with self.assertRaises(ValueError):
                self.solve(self.ids, **options)

    def test_group_receives_error_only_on_second_round(self):
        _, early, _ = self.solve(self.ids, fixed_rounds=1)
        graph, settled, count = self.solve(self.ids, fixed_rounds=2)
        self.assertEqual(count, 2)
        for index in (0, 3):
            self.assertFalse(early[index][0].any())
            self.assertTrue(settled[index][0].any())
        state = graph.states[0]
        inputs = state.group.writes[0][1]
        expected = state.error.flatten(0, 1).T @ inputs.flatten(0, 1) / self.ids.numel()
        torch.testing.assert_close(settled[3][0], expected)

    def test_feature_updates_are_local_to_each_projection(self):
        graph, a, _ = self.solve(self.ids, fixed_rounds=2)
        _, x, activity = graph.states[0].group.features[0]
        x, activity = x.flatten(0, 1), activity.flatten(0, 1)
        expected = 0.01 * activity.T @ (x - activity @ self.expand.weight) / len(x)
        torch.testing.assert_close(a[2][0], expected.detach())
        with torch.no_grad():
            self.down.weight.neg_()
        _, b, _ = self.solve((self.ids + 1) % 3, fixed_rounds=2)
        for index in (1, 2):
            torch.testing.assert_close(a[index], b[index])
        self.assertFalse(torch.equal(a[3][0], b[3][0]))

    def test_residual_groups_pass_only_identity_feedback(self):
        head = nn.Linear(4, 3)
        for rounds in (1, 2):
            graph = LocalGraph()
            group = ResidualGroup()
            first = graph.residual_group(group, group.embedding(self.ids, self.token))
            second = graph.residual_group(
                ResidualGroup(), first.initial + 0.5, residual_parent=first
            )
            directions, _, _, _ = graph.solve(
                self.ids, head, [(self.token.weight,)], fixed_rounds=rounds
            )
            expected = torch.zeros_like(self.token.weight)
            if rounds == 2:
                signal = torch.nn.functional.one_hot(self.ids, 3) - head(
                    second.initial
                ).softmax(-1)
                expected.index_add_(0, self.ids.flatten(), (signal @ head.weight).flatten(0, 1))
                expected /= self.ids.numel()
                self.assertTrue(expected.any())
            torch.testing.assert_close(directions[0][0], expected)

    def test_identity_feedback_requires_a_matching_parent(self):
        graph = LocalGraph()
        parent = graph.residual_group(ResidualGroup(), self.token(self.ids))
        for target, x, norm in (
            (LocalGraph(), parent.initial, None),
            (graph, parent.initial[..., :1], None),
            (graph, parent.initial, self.norm),
        ):
            with self.assertRaises(ValueError):
                target.residual_group(ResidualGroup(), x, norm, residual_parent=parent)
