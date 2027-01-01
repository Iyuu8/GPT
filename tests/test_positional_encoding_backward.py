import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.positional_encoding import pos_encode, pos_encode_backward


def scalar_objective(batch, pos_mat, embeddings, upstream_gradient):
    encoded = pos_encode(batch, pos_mat, embeddings)
    return float(np.sum(encoded * upstream_gradient))


def central_difference(values, objective, step=1e-6):
    gradient = np.zeros_like(values, dtype=np.float64)
    for index in np.ndindex(values.shape):
        original_value = values[index]
        values[index] = original_value + step
        positive = objective()
        values[index] = original_value - step
        negative = objective()
        values[index] = original_value
        gradient[index] = (positive - negative) / (2 * step)
    return gradient


class PosEncodeBackwardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.batch = np.array(
            [
                [2, 1, 2],
                [4, 2, 0],
                [1, 4, 2],
            ],
            dtype=np.int64,
        )
        self.pos_mat = np.array(
            [
                [0.1, -0.2, 0.3],
                [0.4, 0.5, -0.6],
                [-0.7, 0.8, 0.9],
            ],
            dtype=np.float64,
        )
        self.embeddings = np.array(
            [
                [0.2, -0.1, 0.7],
                [1.0, 0.5, -0.3],
                [-0.4, 0.8, 0.1],
                [0.9, -0.6, 0.2],
                [-0.5, 0.3, 1.1],
                [0.6, 0.4, -0.8],
            ],
            dtype=np.float64,
        )
        self.upstream_gradient = np.array(
            [
                [[0.3, -0.7, 1.2], [0.5, 0.1, -0.4], [-0.2, 0.8, 0.6]],
                [[-0.9, 0.4, 0.2], [0.7, -0.3, 1.1], [0.6, 0.5, -0.8]],
                [[1.0, -0.2, 0.3], [-0.6, 0.9, 0.4], [0.2, -1.1, 0.7]],
            ],
            dtype=np.float64,
        )

    def test_returns_position_and_embedding_gradients_with_expected_shapes(self) -> None:
        d_pos, d_embeddings = pos_encode_backward(
            self.upstream_gradient,
            self.batch,
            self.pos_mat,
            self.embeddings,
        )

        self.assertEqual(d_pos.shape, self.pos_mat.shape)
        self.assertEqual(d_embeddings.shape, self.embeddings.shape)
        self.assertTrue(np.isfinite(d_pos).all())
        self.assertTrue(np.isfinite(d_embeddings).all())

    def test_gradients_match_finite_differences_of_positional_encoding(self) -> None:
        d_pos, d_embeddings = pos_encode_backward(
            self.upstream_gradient,
            self.batch,
            self.pos_mat,
            self.embeddings,
        )
        objective = lambda: scalar_objective(
            self.batch,
            self.pos_mat,
            self.embeddings,
            self.upstream_gradient,
        )
        numeric_d_pos = central_difference(self.pos_mat, objective)
        numeric_d_embeddings = central_difference(self.embeddings, objective)

        np.testing.assert_allclose(d_pos, numeric_d_pos, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(
            d_embeddings,
            numeric_d_embeddings,
            rtol=1e-7,
            atol=1e-8,
        )

    def test_repeated_token_ids_accumulate_all_occurrence_gradients(self) -> None:
        d_pos, d_embeddings = pos_encode_backward(
            self.upstream_gradient,
            self.batch,
            self.pos_mat,
            self.embeddings,
        )
        expected_d_embeddings = np.zeros_like(self.embeddings)
        for batch_index in range(self.batch.shape[0]):
            for position in range(self.batch.shape[1]):
                token_id = self.batch[batch_index, position]
                expected_d_embeddings[token_id] += self.upstream_gradient[
                    batch_index, position
                ]

        np.testing.assert_array_equal(d_embeddings, expected_d_embeddings)
        np.testing.assert_array_equal(d_pos, self.upstream_gradient.sum(axis=0))

    def test_unused_vocabulary_rows_have_zero_gradient(self) -> None:
        _, d_embeddings = pos_encode_backward(
            self.upstream_gradient,
            self.batch,
            self.pos_mat,
            self.embeddings,
        )
        used_token_ids = set(self.batch.flatten())
        unused_token_ids = sorted(set(range(len(self.embeddings))) - used_token_ids)

        np.testing.assert_array_equal(
            d_embeddings[unused_token_ids],
            np.zeros((len(unused_token_ids), self.embeddings.shape[1])),
        )

    def test_positions_beyond_current_sequence_have_zero_gradient(self) -> None:
        padded_pos_mat = np.vstack(
            [self.pos_mat, np.array([[1.0, -1.0, 0.5], [0.2, 0.4, -0.8]])]
        )

        d_pos, _ = pos_encode_backward(
            self.upstream_gradient,
            self.batch,
            padded_pos_mat,
            self.embeddings,
        )

        np.testing.assert_array_equal(
            d_pos[: self.batch.shape[1]],
            self.upstream_gradient.sum(axis=0),
        )
        np.testing.assert_array_equal(
            d_pos[self.batch.shape[1] :],
            np.zeros((2, self.embeddings.shape[1])),
        )

    def test_backward_does_not_mutate_upstream_gradient_or_inputs(self) -> None:
        batch_before = self.batch.copy()
        positions_before = self.pos_mat.copy()
        embeddings_before = self.embeddings.copy()
        upstream_before = self.upstream_gradient.copy()

        pos_encode_backward(
            self.upstream_gradient,
            self.batch,
            self.pos_mat,
            self.embeddings,
        )

        np.testing.assert_array_equal(self.batch, batch_before)
        np.testing.assert_array_equal(self.pos_mat, positions_before)
        np.testing.assert_array_equal(self.embeddings, embeddings_before)
        np.testing.assert_array_equal(self.upstream_gradient, upstream_before)


if __name__ == "__main__":
    unittest.main()
