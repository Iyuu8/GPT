import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.layer_norm import (
    init_layer_norm_weights,
    layer_norm,
    layer_norm_backward,
)


def scalar_objective(
    inputs: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    upstream_gradient: np.ndarray,
) -> float:
    normalized, _ = layer_norm(inputs, gamma, beta)
    return float(np.sum(normalized * upstream_gradient))


def central_difference(values: np.ndarray, objective, step: float = 1e-6) -> np.ndarray:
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


class LayerNormBackwardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = np.array(
            [
                [[0.2, -0.7, 1.3, 0.4], [2.0, 0.5, -1.0, 1.5]],
                [[-1.2, 0.8, 0.1, 2.4], [0.3, 1.7, -0.4, -1.1]],
            ],
            dtype=np.float64,
        )
        self.gamma = np.array([[1.2, -0.7, 0.4, 1.8]], dtype=np.float64)
        self.beta = np.array([[-0.2, 0.3, 0.1, -0.5]], dtype=np.float64)
        self.upstream_gradient = np.array(
            [
                [[0.5, -1.0, 0.25, 1.5], [-0.3, 0.8, 1.1, -0.6]],
                [[1.2, 0.4, -0.9, 0.2], [-1.4, 0.7, 0.3, 0.9]],
            ],
            dtype=np.float64,
        )
        _, self.cache = layer_norm(self.inputs, self.gamma, self.beta)

    def test_returns_input_scale_and_shift_gradients_with_expected_shapes(self) -> None:
        d_inputs, d_gamma, d_beta = layer_norm_backward(
            self.upstream_gradient, self.cache
        )

        self.assertEqual(d_inputs.shape, self.inputs.shape)
        self.assertEqual(d_gamma.shape, self.gamma.shape)
        self.assertEqual(d_beta.shape, self.beta.shape)
        self.assertTrue(np.isfinite(d_inputs).all())
        self.assertTrue(np.isfinite(d_gamma).all())
        self.assertTrue(np.isfinite(d_beta).all())

    def test_all_gradients_match_finite_differences_of_layer_norm_output(self) -> None:
        d_inputs, d_gamma, d_beta = layer_norm_backward(
            self.upstream_gradient, self.cache
        )
        numeric_d_inputs = central_difference(
            self.inputs,
            lambda: scalar_objective(
                self.inputs, self.gamma, self.beta, self.upstream_gradient
            ),
        )
        numeric_d_gamma = central_difference(
            self.gamma,
            lambda: scalar_objective(
                self.inputs, self.gamma, self.beta, self.upstream_gradient
            ),
        )
        numeric_d_beta = central_difference(
            self.beta,
            lambda: scalar_objective(
                self.inputs, self.gamma, self.beta, self.upstream_gradient
            ),
        )

        np.testing.assert_allclose(d_inputs, numeric_d_inputs, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(d_gamma, numeric_d_gamma, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(d_beta, numeric_d_beta, rtol=2e-5, atol=2e-7)

    def test_scale_and_shift_gradients_sum_across_batch_and_time(self) -> None:
        _, d_gamma, d_beta = layer_norm_backward(
            self.upstream_gradient, self.cache
        )
        standardized, _, _ = self.cache

        expected_d_gamma = np.sum(
            self.upstream_gradient * standardized,
            axis=(0, 1),
            keepdims=False,
        ).reshape(1, -1)
        expected_d_beta = self.upstream_gradient.sum(axis=(0, 1)).reshape(1, -1)

        np.testing.assert_allclose(d_gamma, expected_d_gamma)
        np.testing.assert_allclose(d_beta, expected_d_beta)

    def test_input_gradient_sums_to_zero_for_each_normalized_position(self) -> None:
        d_inputs, _, _ = layer_norm_backward(
            self.upstream_gradient, self.cache
        )

        np.testing.assert_allclose(
            d_inputs.sum(axis=-1),
            np.zeros(self.inputs.shape[:2]),
            atol=1e-12,
        )

    def test_backward_does_not_mutate_upstream_gradient_or_cached_values(self) -> None:
        upstream_before = self.upstream_gradient.copy()
        inputs_before = self.inputs.copy()
        gamma_before = self.gamma.copy()
        beta_before = self.beta.copy()
        cache_before = tuple(value.copy() for value in self.cache)

        layer_norm_backward(self.upstream_gradient, self.cache)

        np.testing.assert_array_equal(self.upstream_gradient, upstream_before)
        np.testing.assert_array_equal(self.inputs, inputs_before)
        np.testing.assert_array_equal(self.gamma, gamma_before)
        np.testing.assert_array_equal(self.beta, beta_before)
        for actual, expected in zip(self.cache, cache_before):
            np.testing.assert_array_equal(actual, expected)

    def test_default_layer_norm_parameters_are_unit_scale_and_zero_shift(self) -> None:
        gamma, beta = init_layer_norm_weights(h=6)

        self.assertEqual(gamma.shape, (1, 6))
        self.assertEqual(beta.shape, (1, 6))
        np.testing.assert_array_equal(gamma, np.ones((1, 6)))
        np.testing.assert_array_equal(beta, np.zeros((1, 6)))


if __name__ == "__main__":
    unittest.main()
