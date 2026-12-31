import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.embeddings import D, V, init_emdding, transform_embedding


class InitEmbeddingTests(unittest.TestCase):
    def test_custom_dimensions_define_vocabulary_by_embedding_matrix_shape(self) -> None:
        embedding_matrix = init_emdding(vocab_size=37, dim=11)

        self.assertEqual(embedding_matrix.shape, (37, 11))
        self.assertTrue(np.issubdtype(embedding_matrix.dtype, np.floating))
        self.assertTrue(np.isfinite(embedding_matrix).all())

    def test_default_dimensions_match_module_configuration(self) -> None:
        embedding_matrix = init_emdding()

        self.assertEqual(embedding_matrix.shape, (V, D))
        self.assertTrue(np.isfinite(embedding_matrix).all())


class TransformEmbeddingTests(unittest.TestCase):
    def test_maps_a_nontrivial_batch_to_the_corresponding_embedding_vectors(self) -> None:
        embedding_matrix = np.arange(60, dtype=np.float64).reshape(12, 5)
        batch = np.array(
            [
                [9, 2, 9, 0],
                [5, 11, 2, 5],
                [1, 0, 8, 11],
            ],
            dtype=np.int64,
        )
        original_batch = batch.copy()
        original_embeddings = embedding_matrix.copy()

        transformed = transform_embedding(embedding_matrix, batch)

        self.assertEqual(transformed.shape, (3, 4, 5))
        np.testing.assert_array_equal(transformed, embedding_matrix[batch])
        np.testing.assert_array_equal(batch, original_batch)
        np.testing.assert_array_equal(embedding_matrix, original_embeddings)

    def test_same_token_id_maps_to_same_vector_at_any_batch_position(self) -> None:
        embedding_matrix = np.array(
            [[0.1, 0.2], [1.1, 1.2], [2.1, 2.2], [3.1, 3.2]]
        )
        batch = np.array([[3, 1, 3], [0, 3, 2]], dtype=np.int64)

        transformed = transform_embedding(embedding_matrix, batch)

        np.testing.assert_array_equal(transformed[0, 0], transformed[0, 2])
        np.testing.assert_array_equal(transformed[0, 0], transformed[1, 1])
        np.testing.assert_array_equal(transformed[0, 0], embedding_matrix[3])

    def test_single_sequence_keeps_batch_and_time_dimensions(self) -> None:
        embedding_matrix = np.arange(24, dtype=np.float32).reshape(6, 4)
        batch = np.array([[4, 2, 5]], dtype=np.int64)

        transformed = transform_embedding(embedding_matrix, batch)

        self.assertEqual(transformed.shape, (1, 3, 4))
        np.testing.assert_array_equal(
            transformed[0],
            np.array([embedding_matrix[4], embedding_matrix[2], embedding_matrix[5]]),
        )


if __name__ == "__main__":
    unittest.main()
