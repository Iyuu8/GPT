import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.gpt import GPT


class GPTInitializationTests(unittest.TestCase):
    def test_custom_configuration_creates_parameters_with_matching_dimensions(self) -> None:
        np.random.seed(17)
        model = GPT(
            t=7,
            n=9,
            h=8,
            n_heads=2,
            dim=8,
            n_tranformer_blocks=3,
            vocab=23,
        )

        self.assertEqual(model.embeddings.shape, (23, 8))
        self.assertEqual(model.pos_mat.shape, (7, 8))
        self.assertEqual(len(model.transformer_blocks), 3)
        self.assertEqual(model.gamma.shape, (1, 8))
        self.assertEqual(model.beta.shape, (1, 8))
        self.assertEqual(model.W_out.shape, (8, 23))
        self.assertEqual(model.b_out.shape, (1, 23))
        for block in model.transformer_blocks:
            self.assertEqual(block.W_q.shape, (8, 8))
            self.assertEqual(block.W1.shape, (8, 9))
            self.assertEqual(block.W2.shape, (9, 8))

    def test_zero_transformer_blocks_is_a_valid_embedding_to_output_model(self) -> None:
        model = GPT(
            t=4,
            n=6,
            h=4,
            n_heads=2,
            dim=4,
            n_tranformer_blocks=0,
            vocab=11,
        )

        self.assertEqual(model.transformer_blocks, [])


class GPTForwardTests(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(932)
        self.model = GPT(
            t=6,
            n=10,
            h=8,
            n_heads=2,
            dim=8,
            n_tranformer_blocks=2,
            vocab=19,
        )
        self.batch = np.array(
            [
                [0, 7, 7, 18, 3, 5],
                [11, 2, 15, 2, 1, 9],
                [4, 4, 0, 17, 8, 12],
            ],
            dtype=np.int64,
        )

    def test_returns_normalized_vocab_probabilities_and_all_expected_caches(self) -> None:
        probabilities, output_cache, norm_cache, block_caches, returned_batch = (
            self.model.gpt_forward(self.batch)
        )

        batch_size, context_size = self.batch.shape
        vocab_size = self.model.W_out.shape[1]
        hidden_size = self.model.embeddings.shape[1]
        self.assertEqual(probabilities.shape, (batch_size, context_size, vocab_size))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(np.all(probabilities >= 0))
        np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, atol=1e-12)
        np.testing.assert_array_equal(returned_batch, self.batch)

        self.assertEqual(len(output_cache), 2)
        self.assertEqual(output_cache[0].shape, (batch_size, context_size, hidden_size))
        self.assertEqual(output_cache[1].shape, probabilities.shape)
        self.assertEqual(len(norm_cache), 3)
        self.assertEqual(norm_cache[0].shape, (batch_size, context_size, hidden_size))
        self.assertEqual(norm_cache[1].shape, (batch_size, context_size, 1))
        self.assertEqual(norm_cache[2].shape, (1, hidden_size))

        self.assertEqual(len(block_caches), 2)
        for block_cache in block_caches:
            self.assertEqual(len(block_cache), 4)
            norm_1_cache, norm_2_cache, attention_cache, feedforward_cache = block_cache
            self.assertEqual(len(norm_1_cache), 3)
            self.assertEqual(len(norm_2_cache), 3)
            self.assertEqual(len(attention_cache), 6)
            self.assertEqual(len(feedforward_cache), 3)
            self.assertEqual(attention_cache[4].shape, (batch_size, 2, context_size, context_size))
            self.assertEqual(feedforward_cache[0].shape, (batch_size, context_size, hidden_size))

    def test_forward_does_not_modify_token_ids_or_model_parameters(self) -> None:
        batch_before = self.batch.copy()
        embeddings_before = self.model.embeddings.copy()
        positional_before = self.model.pos_mat.copy()
        output_weights_before = self.model.W_out.copy()
        block_weights_before = [
            (
                block.W_q.copy(),
                block.W_k.copy(),
                block.W_v.copy(),
                block.W_o.copy(),
                block.W1.copy(),
                block.W2.copy(),
            )
            for block in self.model.transformer_blocks
        ]

        self.model.gpt_forward(self.batch)

        np.testing.assert_array_equal(self.batch, batch_before)
        np.testing.assert_array_equal(self.model.embeddings, embeddings_before)
        np.testing.assert_array_equal(self.model.pos_mat, positional_before)
        np.testing.assert_array_equal(self.model.W_out, output_weights_before)
        for block, before in zip(self.model.transformer_blocks, block_weights_before):
            for actual, expected in zip(
                (block.W_q, block.W_k, block.W_v, block.W_o, block.W1, block.W2),
                before,
            ):
                np.testing.assert_array_equal(actual, expected)

    def test_causality_prevents_future_tokens_from_changing_prior_probabilities(self) -> None:
        original_batch = np.array([[1, 4, 7, 2, 5, 6]], dtype=np.int64)
        changed_future = original_batch.copy()
        changed_future[:, 3:] = np.array([[18, 0, 12]])

        original_probabilities = self.model.gpt_forward(original_batch)[0]
        changed_probabilities = self.model.gpt_forward(changed_future)[0]

        np.testing.assert_allclose(
            original_probabilities[:, :3],
            changed_probabilities[:, :3],
            rtol=1e-10,
            atol=1e-12,
        )
        self.assertFalse(
            np.allclose(original_probabilities[:, 3:], changed_probabilities[:, 3:])
        )

    def test_repeated_forward_passes_are_deterministic_for_fixed_parameters(self) -> None:
        first_output = self.model.gpt_forward(self.batch)[0]
        second_output = self.model.gpt_forward(self.batch)[0]

        np.testing.assert_array_equal(first_output, second_output)


if __name__ == "__main__":
    unittest.main()
