"""Regression tests for spatial downsampling in ResNet stages."""
import unittest

import torch

from labml_nn.resnet import ResNetBase


class TestResNet(unittest.TestCase):
    def _check_stage_shapes(self, bottlenecks):
        model = ResNetBase(n_blocks=[2, 2, 2], n_channels=[8, 16, 32],
                           bottlenecks=bottlenecks, first_kernel_size=3).eval()
        images = torch.zeros(2, 3, 32, 32)

        # The stem has stride 2. The first stage keeps its spatial size;
        # each subsequent stage halves it only in the first block.
        expected_shapes = [
            (2, 8, 16, 16), (2, 8, 16, 16),
            (2, 16, 8, 8), (2, 16, 8, 8),
            (2, 32, 4, 4), (2, 32, 4, 4),
        ]
        shapes = []

        def record_shape(module, inputs, output):
            shapes.append(tuple(output.shape))

        handles = [block.register_forward_hook(record_shape) for block in model.blocks]
        try:
            with torch.no_grad():
                output = model(images)
        finally:
            for handle in handles:
                handle.remove()

        self.assertEqual(shapes, expected_shapes)
        self.assertEqual(tuple(output.shape), (2, 32))

    def test_residual_blocks(self):
        self._check_stage_shapes(None)

    def test_bottleneck_blocks(self):
        self._check_stage_shapes([4, 8, 16])


if __name__ == '__main__':
    unittest.main()
