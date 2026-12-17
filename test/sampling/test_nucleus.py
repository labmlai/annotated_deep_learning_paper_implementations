"""Check which tokens are passed to the sampler at the top-p threshold."""
import unittest
from unittest.mock import Mock

import torch

from labml_nn.sampling.nucleus import NucleusSampler


class TestNucleusSampler(unittest.TestCase):
    def test_cumulative_threshold(self):
        probs = torch.tensor([
            [0.4, 0.3, 0.2, 0.1],      # The second token crosses the threshold.
            [0.25, 0.25, 0.25, 0.25],  # The second token reaches it exactly.
            [0.7, 0.1, 0.1, 0.1],      # The first token alone is enough.
        ])
        sampler = Mock(return_value=torch.tensor([0, 0, 0]))
        NucleusSampler(0.5, sampler)(probs.log())

        # Inspect the mask directly so the test doesn't depend on random draws.
        logits = sampler.call_args.args[0]
        self.assertEqual(torch.isfinite(logits).tolist(), [
            [True, True, False, False],
            [True, True, False, False],
            [True, False, False, False],
        ])


if __name__ == '__main__':
    unittest.main()
