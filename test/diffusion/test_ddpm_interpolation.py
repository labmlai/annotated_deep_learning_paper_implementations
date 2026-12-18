"""Tests for interpolation between two diffused images."""
import unittest
from unittest.mock import patch

import torch

from labml_nn.diffusion.ddpm import DenoiseDiffusion
from labml_nn.diffusion.ddpm.evaluate import Sampler


class TestDDPMInterpolation(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cpu')
        self.diffusion = DenoiseDiffusion(torch.nn.Identity(), n_steps=4, device=self.device)
        self.sampler = Sampler(self.diffusion, image_channels=1, image_size=2, device=self.device)
        self.t = 2
        self.x1 = torch.zeros(1, 1, 2, 2)
        self.x2 = torch.ones(1, 1, 2, 2)
        self.noise1 = torch.full_like(self.x1, 0.5)
        self.noise2 = torch.full_like(self.x2, -0.5)
        alpha_bar = self.diffusion.alpha_bar[self.t]
        self.x1t = alpha_bar.sqrt() * self.x1 + (1 - alpha_bar).sqrt() * self.noise1
        self.x2t = alpha_bar.sqrt() * self.x2 + (1 - alpha_bar).sqrt() * self.noise2

    def test_interpolate_in_diffused_space(self):
        for weight in (0., 0.25, 1.):
            with self.subTest(weight=weight):
                with patch('torch.randn_like', side_effect=[self.noise1, self.noise2]) as noise, \
                        patch.object(self.sampler, '_sample_x0', side_effect=lambda xt, t: xt) as denoise:
                    result = self.sampler.interpolate(self.x1, self.x2, weight, t_=self.t)

                expected = (1 - weight) * self.x1t + weight * self.x2t
                torch.testing.assert_close(result, expected)
                self.assertEqual(noise.call_count, 2)
                denoise.assert_called_once()
                self.assertEqual(denoise.call_args.args[1], self.t)

    def test_animation_reuses_diffused_endpoints(self):
        with patch('torch.randn_like', side_effect=[self.noise1, self.noise2]) as noise, \
                patch.object(self.sampler, '_sample_x0', side_effect=lambda xt, t: xt) as denoise, \
                patch.object(self.sampler, 'show_image'), \
                patch.object(self.sampler, 'make_video') as video, \
                patch('labml_nn.diffusion.ddpm.evaluate.monit.iterate', return_value=range(3)):
            self.sampler.interpolate_animate(self.x1[0], self.x2[0], n_frames=2, t_=self.t)

        # Each endpoint is noised once, even though there are three frames.
        self.assertEqual(noise.call_count, 2)
        self.assertEqual(denoise.call_count, 3)
        self.assertEqual([call.args[1] for call in denoise.call_args_list], [self.t] * 3)
        video.assert_called_once()
        frames = video.call_args.args[0]
        self.assertEqual(len(frames), 3)
        for i, frame in enumerate(frames):
            expected = (1 - i / 2) * self.x1t[0] + (i / 2) * self.x2t[0]
            torch.testing.assert_close(frame, expected)


if __name__ == '__main__':
    unittest.main()
