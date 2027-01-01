import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.feed_forward import fnn, fnn_backward


def scalar_objective(inputs, w1, b1, w2, b2, upstream_gradient):
    output, _ = fnn(inputs, (w1, b1, w2, b2))
    return float(np.sum(output * upstream_gradient))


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


class FnnBackwardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = np.array(
            [
                [[0.2, -0.4, 0.7], [1.1, 0.3, -0.2], [-0.5, 0.8, 0.1]],
                [[0.6, -0.9, 0.4], [-1.2, 0.5, 0.9], [0.3, 1.7, -0.4]],
            ],
            dtype=np.float64,
        )
        self.w1 = np.array(
            [
                [0.3, -0.2, 0.1, 0.4],
                [-0.1, 0.25, 0.2, -0.3],
                [0.2, 0.1, -0.15, 0.2],
            ],
            dtype=np.float64,
        )
        self.b1 = np.array([[0.8, -0.8, 0.7, -0.7]], dtype=np.float64)
        self.w2 = np.array(
            [
                [0.2, -0.5, 0.4],
                [-0.3, 0.1, 0.6],
                [0.7, 0.2, -0.4],
                [0.5, -0.2, 0.3],
            ],
            dtype=np.float64,
        )
        self.b2 = np.array([[0.1, -0.2, 0.3]], dtype=np.float64)
        self.upstream_gradient = np.array(
            [
                [[0.4, -0.7, 1.2], [-0.3, 0.8, 0.2], [1.1, -0.5, 0.6]],
                [[-0.9, 0.3, 0.7], [0.5, 1.0, -0.4], [-0.2, 0.6, -1.1]],
            ],
            dtype=np.float64,
        )
        _, self.cache = fnn(
            self.inputs, (self.w1, self.b1, self.w2, self.b2)
        )
        self.assertTrue(np.all(np.abs(self.cache[1]) > 0.1))

    def test_returns_input_and_parameter_gradients_with_expected_shapes(self) -> None:
        gradients = fnn_backward(
            self.upstream_gradient, self.cache, self.w1, self.w2
        )

        self.assertEqual(len(gradients), 5)
        d_inputs, d_w1, d_b1, d_w2, d_b2 = gradients
        self.assertEqual(d_inputs.shape, self.inputs.shape)
        self.assertEqual(d_w1.shape, self.w1.shape)
        self.assertEqual(d_b1.shape, self.b1.shape)
        self.assertEqual(d_w2.shape, self.w2.shape)
        self.assertEqual(d_b2.shape, self.b2.shape)
        self.assertTrue(all(np.isfinite(gradient).all() for gradient in gradients))

    def test_all_gradients_match_central_finite_differences(self) -> None:
        d_inputs, d_w1, d_b1, d_w2, d_b2 = fnn_backward(
            self.upstream_gradient, self.cache, self.w1, self.w2
        )

        objective = lambda: scalar_objective(
            self.inputs,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
            self.upstream_gradient,
        )
        numeric_d_inputs = central_difference(self.inputs, objective)
        numeric_d_w1 = central_difference(self.w1, objective)
        numeric_d_b1 = central_difference(self.b1, objective)
        numeric_d_w2 = central_difference(self.w2, objective)
        numeric_d_b2 = central_difference(self.b2, objective)

        np.testing.assert_allclose(d_inputs, numeric_d_inputs, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(d_w1, numeric_d_w1, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(d_b1, numeric_d_b1, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(d_w2, numeric_d_w2, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(d_b2, numeric_d_b2, rtol=2e-5, atol=2e-7)

    def test_bias_gradients_aggregate_contributions_across_batch_and_time(self) -> None:
        d_inputs, _, d_b1, _, d_b2 = fnn_backward(
            self.upstream_gradient, self.cache, self.w1, self.w2
        )
        _, z, activations = self.cache
        d_a = self.upstream_gradient @ self.w2.T
        d_z = d_a * (z > 0)

        np.testing.assert_allclose(d_b1, d_z.sum(axis=(0, 1), keepdims=True).reshape(1, -1))
        np.testing.assert_allclose(
            d_b2,
            self.upstream_gradient.sum(axis=(0, 1), keepdims=True).reshape(1, -1),
        )
        self.assertEqual(d_inputs.shape, self.inputs.shape)
        self.assertEqual(activations.shape, z.shape)

    def test_backward_does_not_mutate_inputs_weights_upstream_gradient_or_cache(self) -> None:
        arrays = (
            self.inputs,
            self.w1,
            self.b1,
            self.w2,
            self.b2,
            self.upstream_gradient,
            *self.cache,
        )
        before = tuple(array.copy() for array in arrays)

        fnn_backward(self.upstream_gradient, self.cache, self.w1, self.w2)

        for actual, expected in zip(arrays, before):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
