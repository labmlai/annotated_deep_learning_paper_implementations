import math
import unittest

import torch

from labml_nn.transformers.label_smoothing_loss import LabelSmoothingLoss


class TestLabelSmoothingLoss(unittest.TestCase):
    def test_zero_padding_probability(self):
        loss = LabelSmoothingLoss(5, padding_idx=0, smoothing=0.1)
        # The first point in the example curve, followed by a padding row.
        log_probs = torch.tensor([[0., 0.25, 0.25, 0.25, 0.25],
                                  [1., 0., 0., 0., 0.]], dtype=torch.double).log().requires_grad_()
        value = loss(log_probs, torch.tensor([1, 0]))

        expected = 0.9 * math.log(0.9 / 0.25) + 0.1 * math.log(0.1 / 0.75)
        self.assertAlmostEqual(value.item(), expected)
        value.backward()
        torch.testing.assert_close(log_probs.grad, -loss.true_dist)

    def test_zero_probability_for_positive_target_mass(self):
        loss = LabelSmoothingLoss(3, padding_idx=0, smoothing=0.1)
        log_probs = torch.tensor([[0., 1., 0.]]).log()
        self.assertEqual(loss(log_probs, torch.tensor([1])).item(), math.inf)


if __name__ == '__main__':
    unittest.main()
