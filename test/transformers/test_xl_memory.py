"""Regression tests for Transformer-XL memory across sequential batches."""
import unittest
from unittest.mock import patch

import torch

from labml_nn.helpers.metrics import SimpleStateModule
from labml_nn.transformers.xl import experiment


class TestXLMemory(unittest.TestCase):
    def test_separate_trainer_states(self):
        memory = SimpleStateModule()
        train = memory.create_state()
        valid = memory.create_state()
        memory.set_state(train)
        memory.set('train')
        memory.set_state(valid)
        self.assertIsNone(memory.get())
        memory.set('valid')
        memory.set_state(train)
        self.assertEqual(memory.get(), 'train')
        memory.on_epoch_start()
        self.assertIsNone(memory.get())
        memory.set_state(valid)
        self.assertEqual(memory.get(), 'valid')

    @torch.no_grad()
    def test_batch_size_changes(self):
        c = experiment.Configs()
        c.device = torch.device('cpu')
        c.n_tokens = 8
        c.d_model = 4
        c.heads = 1
        c.d_ff = 8
        c.n_layers = 1
        c.model = experiment.autoregressive_model(c)
        for module in (c.memory, c.accuracy):
            module.set_state(module.create_state())

        # A shorter sequence keeps its history. A different batch size starts fresh.
        with patch.object(experiment, 'tracker'), patch('labml_nn.helpers.metrics.tracker'), \
                patch('labml_nn.transformers.mha.tracker'):
            for length, batch, expected in [(3, 4, 3), (1, 4, 4), (2, 2, 2), (3, 4, 3)]:
                tokens = torch.zeros(length, batch, dtype=torch.long)
                c.step((tokens, tokens), None)
                self.assertEqual(c.memory.get()[0].shape, (expected, batch, c.d_model))
