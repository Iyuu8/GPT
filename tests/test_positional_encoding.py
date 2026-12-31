import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.positional_encoding import init_positional_encoding, pos_encode


class InitPositionalEncodingTests(unittest.TestCase):
    def test_custom_context_and_embedding_dimensions_define_matrix_shape(self) -> None:
        positional_matrix = init_positional_encoding(context_size=23, dim=7)

        self.assertEqual(positional_matrix.shape, (23, 7))
        self.assertTrue(np.issubdtype(positional_matrix.dtype, np.floating))
        self.assertTrue(np.isfinite(positional_matrix).all())

    def test_default_dimensions_match_model_context_and_embedding_size(self) -> None:
        from src.dataset import T
        from src.embeddings import D

        positional_matrix = init_positional_encoding()

        self.assertEqual(positional_matrix.shape, (T, D))
        self.assertTrue(np.isfinite(positional_matrix).all())


class PosEncodeTests(unittest.TestCase):
    def test_adds_each_position_vector_to_every_batch_sequence(self) -> None:
        embeddings = np.arange(40, dtype=np.float64).reshape(10, 4)
        batch = np.array(
            [
                [7, 1, 7, 3, 0],
                [2, 9, 1, 6, 2],
                [4, 4, 8, 5, 9],
            ],
            dtype=np.int64,
        )
        positional_matrix = np.array(
            [
                [0.1, 0.2, 0.3, 0.4],
                [1.1, 1.2, 1.3, 1.4],
                [2.1, 2.2, 2.3, 2.4],
                [3.1, 3.2, 3.3, 3.4],
                [4.1, 4.2, 4.3, 4.4],
            ]
        )
        expected = embeddings[batch] + positional_matrix[np.newaxis, :, :]

        encoded = pos_encode(batch, positional_matrix, embeddings)

        self.assertEqual(encoded.shape, (3, 5, 4))
        np.testing.assert_allclose(encoded, expected)

    def test_identical_tokens_at_different_positions_receive_different_positions(self) -> None:
        embeddings = np.array(
            [
                [0.0, 0.0, 0.0],
                [10.0, 20.0, 30.0],
            ]
        )
        batch = np.array([[1, 1, 0], [1, 0, 1]], dtype=np.int64)
        positional_matrix = np.array(
            [
                [0.1, 0.2, 0.3],
                [1.1, 1.2, 1.3],
                [2.1, 2.2, 2.3],
            ]
        )

        encoded = pos_encode(batch, positional_matrix, embeddings)

        np.testing.assert_allclose(encoded[0, 0], embeddings[1] + positional_matrix[0])
        np.testing.assert_allclose(encoded[0, 1], embeddings[1] + positional_matrix[1])
        np.testing.assert_allclose(encoded[0, 2], embeddings[0] + positional_matrix[2])
        self.assertFalse(np.array_equal(encoded[0, 0], encoded[0, 1]))

    def test_does_not_modify_embeddings_positions_or_batch(self) -> None:
        embeddings = np.arange(20, dtype=np.float32).reshape(5, 4)
        positional_matrix = np.arange(12, dtype=np.float32).reshape(3, 4) / 10
        batch = np.array([[1, 4, 2], [0, 3, 1]], dtype=np.int64)
        embeddings_before = embeddings.copy()
        positional_before = positional_matrix.copy()
        batch_before = batch.copy()

        encoded = pos_encode(batch, positional_matrix, embeddings)

        np.testing.assert_array_equal(embeddings, embeddings_before)
        np.testing.assert_array_equal(positional_matrix, positional_before)
        np.testing.assert_array_equal(batch, batch_before)
        self.assertFalse(np.shares_memory(encoded, embeddings))
        self.assertFalse(np.shares_memory(encoded, positional_matrix))


if __name__ == "__main__":
    unittest.main()
