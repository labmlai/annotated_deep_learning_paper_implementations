import unittest

import torch

from labml_nn.transformers.alibi import get_alibi_biases


class TestAlibi(unittest.TestCase):
    def test_recent_keys_remain_distinguishable_in_bfloat16(self):
        length = 2048
        mask = torch.ones(1, length, dtype=torch.bool)
        scores = torch.zeros(1, length, 8, dtype=torch.bfloat16)
        scores[0, -2, 0] = 1.5

        expected = torch.arange(1 - length, 1) * 0.5
        expected[-2] += 1.5
        scores += get_alibi_biases(8, mask)
        actual = scores[0, :, 0].float().softmax(dim=0)
        torch.testing.assert_close(actual, expected.softmax(dim=0))
