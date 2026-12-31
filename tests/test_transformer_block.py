import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.transformer_block import TransformerBlock


class TransformerBlockInitializationTests(unittest.TestCase):
    def test_custom_configuration_creates_parameters_for_each_sublayer(self) -> None:
        block = TransformerBlock(n=9, h=8, n_heads=2, dim=8)

        self.assertEqual(block.n, 9)
        self.assertEqual(block.h, 8)
        self.assertEqual(block.dim, 8)
        self.assertEqual(block.n_heads, 2)

        for name in ("W_q", "W_k", "W_v", "W_o"):
            matrix = getattr(block, name)
            self.assertEqual(matrix.shape, (8, 8))
            self.assertTrue(np.isfinite(matrix).all())

        self.assertEqual(block.W1.shape, (8, 9))
        self.assertEqual(block.b1.shape, (1, 9))
        self.assertEqual(block.W2.shape, (9, 8))
        self.assertEqual(block.b2.shape, (1, 8))
        self.assertEqual(block.gamma1.shape, (1, 8))
        self.assertEqual(block.beta1.shape, (1, 8))
        np.testing.assert_array_equal(block.gamma1, np.ones((1, 8)))
        np.testing.assert_array_equal(block.beta1, np.zeros((1, 8)))


class TransformerBlockForwardTests(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(124)
        self.block = TransformerBlock(n=10, h=8, n_heads=2, dim=8)
        self.inputs = np.random.default_rng(2026).normal(size=(3, 5, 8))

    def test_forward_preserves_batch_time_and_feature_dimensions(self) -> None:
        output, cache = self.block.block_forward(self.inputs)

        self.assertEqual(output.shape, self.inputs.shape)
        self.assertTrue(np.isfinite(output).all())
        self.assertEqual(len(cache), 4)

    def test_forward_cache_exposes_both_norms_attention_and_feedforward(self) -> None:
        _, cache = self.block.block_forward(self.inputs)
        norm_1_cache, norm_2_cache, attention_cache, feedforward_cache = cache

        self.assertEqual(len(norm_1_cache), 3)
        self.assertEqual(len(norm_2_cache), 3)
        self.assertEqual(len(attention_cache), 6)
        self.assertEqual(len(feedforward_cache), 3)
        self.assertEqual(norm_1_cache[0].shape, self.inputs.shape)
        self.assertEqual(norm_2_cache[0].shape, self.inputs.shape)
        self.assertEqual(attention_cache[4].shape, (3, 2, 5, 5))
        self.assertEqual(feedforward_cache[0].shape, self.inputs.shape)

    def test_forward_does_not_mutate_input(self) -> None:
        inputs_before = self.inputs.copy()

        self.block.block_forward(self.inputs)

        np.testing.assert_array_equal(self.inputs, inputs_before)

    def test_single_sequence_input_keeps_batch_dimension(self) -> None:
        single_sequence = np.random.default_rng(44).normal(size=(1, 5, 8))

        output, _ = self.block.block_forward(single_sequence)

        self.assertEqual(output.shape, (1, 5, 8))
        self.assertTrue(np.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
