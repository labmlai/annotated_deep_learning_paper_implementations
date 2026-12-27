"""Regression test for the query and neighbor projections in GATv2."""
import unittest

import torch

from labml_nn.graphs.gatv2 import GraphAttentionV2Layer


class TestGraphAttentionV2Layer(unittest.TestCase):
    def test_distinct_query_and_neighbor_projections(self):
        layer = GraphAttentionV2Layer(1, 1, 1, dropout=0., share_weights=False)
        with torch.no_grad():
            layer.linear_l.weight.fill_(1.)
            layer.linear_r.weight.fill_(2.)
            layer.attn.weight.fill_(1.)

        h = torch.tensor([[1.], [2.]])
        adj = torch.tensor([[[True], [True]], [[False], [True]]])

        # Query 0 scores its two neighbors as 1 + 2*1 and 1 + 2*2.
        # Query 1 can only attend to itself.
        weights = torch.softmax(torch.tensor([3., 5.]), dim=0)
        expected = torch.stack([weights @ torch.tensor([2., 4.]), torch.tensor(4.)])
        torch.testing.assert_close(layer(h, adj).squeeze(-1), expected)


if __name__ == '__main__':
    unittest.main()
