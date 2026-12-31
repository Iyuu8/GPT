import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.attention import (
    H,
    N_HEADS,
    attention_forward,
    attention_forward_single,
    init_weights_attention,
    init_weights_attention_single,
    softmax,
)


class SoftmaxTests(unittest.TestCase):
    def test_normalizes_each_last_axis_row_for_batched_scores(self) -> None:
        scores = np.array(
            [
                [[1.0, 2.0, 3.0], [-4.0, -2.0, 0.0]],
                [[0.0, 0.0, 0.0], [8.0, 7.0, 6.0]],
            ]
        )

        probabilities = softmax(scores)

        self.assertEqual(probabilities.shape, scores.shape)
        self.assertTrue(np.all(probabilities >= 0))
        np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0)
        np.testing.assert_allclose(
            probabilities[0, 0],
            np.exp(scores[0, 0]) / np.exp(scores[0, 0]).sum(),
        )

    def test_is_numerically_stable_for_large_finite_logits(self) -> None:
        scores = np.array([[10_000.0, 10_001.0, 9_999.0], [-10_000.0, -9_999.0, -10_001.0]])

        probabilities = softmax(scores)

        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(2))
        self.assertGreater(probabilities[0, 1], probabilities[0, 0])
        self.assertGreater(probabilities[1, 1], probabilities[1, 0])


class AttentionWeightInitializationTests(unittest.TestCase):
    def test_single_head_weights_have_requested_projection_shapes(self) -> None:
        query, key, value = init_weights_attention_single(dim=6, h=10)

        self.assertEqual(query.shape, (6, 10))
        self.assertEqual(key.shape, (6, 10))
        self.assertEqual(value.shape, (6, 10))
        for matrix in (query, key, value):
            self.assertTrue(np.issubdtype(matrix.dtype, np.floating))
            self.assertTrue(np.isfinite(matrix).all())

    def test_multi_head_weights_include_output_projection(self) -> None:
        query, key, value, output = init_weights_attention(dim=7, h=12)

        for matrix in (query, key, value, output):
            self.assertEqual(matrix.shape, (7, 12))
            self.assertTrue(np.issubdtype(matrix.dtype, np.floating))
            self.assertTrue(np.isfinite(matrix).all())

    def test_default_weight_shapes_match_attention_configuration(self) -> None:
        single_weights = init_weights_attention_single()
        multi_weights = init_weights_attention()

        self.assertEqual([matrix.shape for matrix in single_weights], [(128, H)] * 3)
        self.assertEqual([matrix.shape for matrix in multi_weights], [(128, H)] * 4)


class SingleHeadAttentionTests(unittest.TestCase):
    def test_zero_query_and_key_projections_average_causal_value_prefixes(self) -> None:
        inputs = np.array(
            [[[1.0, 10.0], [3.0, 30.0], [6.0, 60.0], [10.0, 100.0]]]
        )
        zeros = np.zeros((2, 2))
        value_projection = np.eye(2)

        output, cache = attention_forward_single(
            inputs, zeros, zeros, value_projection
        )

        expected = np.array(
            [[[1.0, 10.0], [2.0, 20.0], [10.0 / 3, 100.0 / 3], [5.0, 50.0]]]
        )
        np.testing.assert_allclose(output, expected)
        np.testing.assert_allclose(
            cache[4],
            np.array(
                [
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.5, 0.5, 0.0, 0.0],
                        [1 / 3, 1 / 3, 1 / 3, 0.0],
                        [0.25, 0.25, 0.25, 0.25],
                    ]
                ]
            ),
        )

    def test_causal_mask_prevents_future_tokens_affecting_earlier_outputs(self) -> None:
        inputs = np.array(
            [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]]]
        )
        changed_future = inputs.copy()
        changed_future[:, 2:, :] = np.array([[[100.0, -200.0], [-300.0, 400.0]]])
        query = np.array([[0.7, -0.3], [0.2, 0.8]])
        key = np.array([[0.5, 0.1], [-0.4, 0.9]])
        value = np.array([[1.0, 0.2], [-0.3, 0.7]])

        original_output, _ = attention_forward_single(inputs, query, key, value)
        changed_output, _ = attention_forward_single(
            changed_future, query, key, value
        )

        np.testing.assert_allclose(original_output[:, :2], changed_output[:, :2])
        self.assertFalse(np.allclose(original_output[:, 2:], changed_output[:, 2:]))

    def test_returns_attention_cache_with_shapes_matching_forward_contract(self) -> None:
        inputs = np.arange(24, dtype=np.float64).reshape(2, 3, 4) / 10
        weights = [np.eye(4) for _ in range(3)]

        output, cache = attention_forward_single(inputs, *weights)

        self.assertEqual(output.shape, (2, 3, 4))
        self.assertEqual(len(cache), 5)
        x, query, key, value, attention_weights = cache
        self.assertEqual(x.shape, (2, 3, 4))
        self.assertEqual(query.shape, (2, 3, 4))
        self.assertEqual(key.shape, (2, 3, 4))
        self.assertEqual(value.shape, (2, 3, 4))
        self.assertEqual(attention_weights.shape, (2, 3, 3))


class MultiHeadAttentionTests(unittest.TestCase):
    def test_zero_query_and_key_projections_average_prefix_and_apply_output_projection(self) -> None:
        inputs = np.array(
            [
                [[1.0, 10.0, 100.0, 1000.0], [3.0, 30.0, 300.0, 3000.0], [8.0, 80.0, 800.0, 8000.0]],
                [[2.0, 20.0, 200.0, 2000.0], [4.0, 40.0, 400.0, 4000.0], [9.0, 90.0, 900.0, 9000.0]],
            ]
        )
        zero_projection = np.zeros((4, 4))
        identity = np.eye(4)

        output, cache = attention_forward(
            inputs,
            zero_projection,
            zero_projection,
            identity,
            identity,
            n_heads=2,
        )

        expected = np.array(
            [
                [[1.0, 10.0, 100.0, 1000.0], [2.0, 20.0, 200.0, 2000.0], [4.0, 40.0, 400.0, 4000.0]],
                [[2.0, 20.0, 200.0, 2000.0], [3.0, 30.0, 300.0, 3000.0], [5.0, 50.0, 500.0, 5000.0]],
            ]
        )
        np.testing.assert_allclose(output, expected)
        self.assertEqual(cache[4].shape, (2, 2, 3, 3))
        np.testing.assert_allclose(
            cache[4],
            np.broadcast_to(
                np.array(
                    [
                        [1.0, 0.0, 0.0],
                        [0.5, 0.5, 0.0],
                        [1 / 3, 1 / 3, 1 / 3],
                    ]
                ),
                (2, 2, 3, 3),
            ),
        )

    def test_causal_mask_applies_independently_for_each_batch_and_head(self) -> None:
        inputs = np.array(
            [
                [[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0], [3.0, 4.0, 1.0, 2.0]],
                [[4.0, 3.0, 2.0, 1.0], [1.0, 3.0, 2.0, 4.0], [2.0, 4.0, 3.0, 1.0]],
            ]
        )
        zero = np.zeros((4, 4))
        identity = np.eye(4)

        _, cache = attention_forward(
            inputs, zero, zero, identity, identity, n_heads=2
        )
        weights = cache[4]

        self.assertEqual(weights.shape, (2, 2, 3, 3))
        self.assertTrue(np.all(weights[:, :, 0, 1:] == 0))
        self.assertTrue(np.all(weights[:, :, 1, 2] == 0))
        np.testing.assert_allclose(weights.sum(axis=-1), 1.0)

    def test_changing_future_tokens_cannot_change_prior_outputs(self) -> None:
        inputs = np.array(
            [[[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]]
        )
        changed_future = inputs.copy()
        changed_future[:, 2:, :] = np.array([[[50.0, -20.0, 30.0, -40.0], [-10.0, 60.0, -70.0, 80.0]]])
        query = np.array([[0.2, 0.1, -0.3, 0.4], [0.5, -0.2, 0.1, 0.3], [-0.4, 0.6, 0.2, -0.1], [0.3, 0.2, 0.5, -0.6]])
        key = np.array([[0.4, -0.1, 0.2, 0.3], [-0.2, 0.5, 0.3, 0.1], [0.6, 0.2, -0.4, 0.1], [0.1, 0.3, 0.2, 0.5]])
        value = np.array([[0.3, 0.2, 0.1, -0.1], [0.2, -0.3, 0.4, 0.1], [-0.1, 0.5, 0.3, 0.2], [0.4, 0.1, -0.2, 0.3]])
        output_projection = np.array([[1.0, 0.1, 0.0, 0.2], [0.0, 1.0, 0.3, 0.1], [0.2, 0.0, 1.0, 0.1], [0.1, 0.2, 0.0, 1.0]])

        original_output, _ = attention_forward(
            inputs, query, key, value, output_projection, n_heads=2
        )
        changed_output, _ = attention_forward(
            changed_future, query, key, value, output_projection, n_heads=2
        )

        np.testing.assert_allclose(original_output[:, :2], changed_output[:, :2])
        self.assertFalse(np.allclose(original_output[:, 2:], changed_output[:, 2:]))

    def test_returns_split_head_cache_and_projected_output(self) -> None:
        rng = np.random.default_rng(42)
        inputs = rng.normal(size=(3, 7, 8))
        projections = [rng.normal(size=(8, 8)) / 5 for _ in range(4)]

        output, cache = attention_forward(
            inputs, *projections, n_heads=4
        )

        self.assertEqual(output.shape, (3, 7, 8))
        self.assertEqual(len(cache), 6)
        x, query, key, value, weights, concatenated = cache
        self.assertEqual(x.shape, (3, 7, 8))
        self.assertEqual(query.shape, (3, 4, 7, 2))
        self.assertEqual(key.shape, (3, 4, 7, 2))
        self.assertEqual(value.shape, (3, 4, 7, 2))
        self.assertEqual(weights.shape, (3, 4, 7, 7))
        self.assertEqual(concatenated.shape, (3, 7, 8))
        self.assertTrue(np.isfinite(output).all())
        self.assertTrue(np.all(weights[:, :, np.triu_indices(7, k=1)[0], np.triu_indices(7, k=1)[1]] == 0))
        np.testing.assert_allclose(weights.sum(axis=-1), 1.0)

    def test_default_head_count_is_used_when_not_specified(self) -> None:
        inputs = np.ones((2, 5, H))
        weights = [np.eye(H) for _ in range(4)]

        output, cache = attention_forward(inputs, *weights)

        self.assertEqual(output.shape, (2, 5, H))
        self.assertEqual(cache[1].shape, (2, N_HEADS, 5, H // N_HEADS))


if __name__ == "__main__":
    unittest.main()
