"""Regression tests for applying rotary embeddings to complete feature pairs."""
import unittest

import torch

from labml_nn.transformers.rope import RotaryPEMultiHeadAttention, RotaryPositionalEmbeddings
from labml_nn.transformers.rope.value_pe import RotaryValuePEMultiHeadAttention


class TestRotaryWidths(unittest.TestCase):
    def test_one_rotary_feature_is_unchanged(self):
        x = torch.arange(12, dtype=torch.float32).reshape(3, 1, 1, 4)

        torch.testing.assert_close(RotaryPositionalEmbeddings(1)(x), x)

    def test_query_and_key_rotation_uses_complete_pairs(self):
        x = torch.arange(36, dtype=torch.float32).reshape(3, 1, 2, 6) / 36
        # The default fraction requests three features per head. The reference rotates two.
        attention = RotaryPEMultiHeadAttention(heads=2, d_model=12)
        reference = RotaryPEMultiHeadAttention(heads=2, d_model=12, rope_percentage=0.4)

        torch.testing.assert_close(attention.get_scores(x, x), reference.get_scores(x, x))

    def test_value_rotation_uses_complete_pairs(self):
        x = torch.arange(36, dtype=torch.float32).reshape(3, 1, 12) / 36
        attention = RotaryValuePEMultiHeadAttention(heads=2, d_model=12, rope_percentage=0.4)
        reference = RotaryValuePEMultiHeadAttention(heads=2, d_model=12, rope_percentage=0.4,
                                                    rope_value_percentage=0.4)
        reference.load_state_dict(attention.state_dict())

        torch.testing.assert_close(
            attention(query=x, key=x, value=x),
            reference(query=x, key=x, value=x),
        )
