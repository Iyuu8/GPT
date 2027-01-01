import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.output_layer import output_backward, output_forward, init_output_weights


def mean_cross_entropy_from_logits(
    inputs: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    targets: np.ndarray,
) -> float:
    logits = inputs @ weights + bias
    max_logits = logits.max(axis=-1, keepdims=True)
    log_normalizer = max_logits + np.log(
        np.exp(logits - max_logits).sum(axis=-1, keepdims=True)
    )
    target_logits = np.take_along_axis(
        logits, targets[..., np.newaxis], axis=-1
    )
    return float((log_normalizer - target_logits).mean())


def central_difference(
    values: np.ndarray,
    objective,
    step: float = 1e-6,
) -> np.ndarray:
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


class OutputBackwardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = np.array(
            [
                [[0.2, -0.4, 0.7], [1.1, 0.3, -0.2]],
                [[-0.5, 0.8, 0.1], [0.6, -0.9, 0.4]],
            ],
            dtype=np.float64,
        )
        self.weights = np.array(
            [
                [0.3, -0.2, 0.5, 0.1],
                [-0.4, 0.6, -0.1, 0.2],
                [0.7, 0.1, -0.3, -0.5],
            ],
            dtype=np.float64,
        )
        self.bias = np.array([[0.05, -0.1, 0.2, -0.15]], dtype=np.float64)
        self.targets = np.array([[2, 0], [3, 1]], dtype=np.int64)
        self.probabilities, self.cache = output_forward(
            self.inputs, self.weights, self.bias
        )

    def test_returns_input_weight_and_bias_gradients_with_expected_shapes(self) -> None:
        d_inputs, d_weights, d_bias = output_backward(
            self.weights, self.cache, self.targets
        )

        self.assertEqual(d_inputs.shape, self.inputs.shape)
        self.assertEqual(d_weights.shape, self.weights.shape)
        self.assertEqual(d_bias.shape, self.bias.shape)
        self.assertTrue(np.isfinite(d_inputs).all())
        self.assertTrue(np.isfinite(d_weights).all())
        self.assertTrue(np.isfinite(d_bias).all())

    def test_gradients_match_finite_differences_of_mean_softmax_cross_entropy(self) -> None:
        d_inputs, d_weights, d_bias = output_backward(
            self.weights, self.cache, self.targets
        )
        numeric_d_inputs = central_difference(
            self.inputs,
            lambda: mean_cross_entropy_from_logits(
                self.inputs, self.weights, self.bias, self.targets
            ),
        )
        numeric_d_weights = central_difference(
            self.weights,
            lambda: mean_cross_entropy_from_logits(
                self.inputs, self.weights, self.bias, self.targets
            ),
        )
        numeric_d_bias = central_difference(
            self.bias,
            lambda: mean_cross_entropy_from_logits(
                self.inputs, self.weights, self.bias, self.targets
            ),
        )

        np.testing.assert_allclose(d_inputs, numeric_d_inputs, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(d_weights, numeric_d_weights, rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(d_bias, numeric_d_bias, rtol=2e-5, atol=2e-7)

    def test_bias_gradient_equals_mean_probability_error_per_class(self) -> None:
        d_inputs, _, d_bias = output_backward(
            self.weights, self.cache, self.targets
        )
        expected_bias_gradient = self.probabilities.copy().reshape(-1, 4)
        expected_bias_gradient[np.arange(self.targets.size), self.targets.flatten()] -= 1
        expected_bias_gradient = expected_bias_gradient.mean(axis=0, keepdims=True)

        np.testing.assert_allclose(d_bias, expected_bias_gradient)
        np.testing.assert_allclose(d_bias.sum(), 0.0, atol=1e-15)
        self.assertEqual(d_inputs.shape, self.inputs.shape)

    def test_backward_does_not_mutate_weights_cache_probabilities_or_targets(self) -> None:
        weights_before = self.weights.copy()
        inputs_before = self.inputs.copy()
        probabilities_before = self.probabilities.copy()
        targets_before = self.targets.copy()

        output_backward(self.weights, self.cache, self.targets)

        np.testing.assert_array_equal(self.weights, weights_before)
        np.testing.assert_array_equal(self.inputs, inputs_before)
        np.testing.assert_array_equal(self.probabilities, probabilities_before)
        np.testing.assert_array_equal(self.targets, targets_before)

    def test_single_example_single_token_produces_finite_gradients(self) -> None:
        inputs = np.array([[[0.25, -0.75]]], dtype=np.float64)
        weights = np.array([[0.2, -0.3, 0.5], [-0.4, 0.1, 0.6]])
        bias = np.array([[0.0, 0.1, -0.2]])
        targets = np.array([[1]], dtype=np.int64)
        _, cache = output_forward(inputs, weights, bias)

        d_inputs, d_weights, d_bias = output_backward(weights, cache, targets)

        self.assertEqual(d_inputs.shape, (1, 1, 2))
        self.assertEqual(d_weights.shape, (2, 3))
        self.assertEqual(d_bias.shape, (1, 3))
        self.assertTrue(
            all(
                np.isfinite(gradient).all()
                for gradient in (d_inputs, d_weights, d_bias)
            )
        )


class OutputWeightInitializationTests(unittest.TestCase):
    def test_custom_hidden_and_vocabulary_sizes_set_parameter_shapes(self) -> None:
        weights, bias = init_output_weights(h=6, vocab=17)

        self.assertEqual(weights.shape, (6, 17))
        self.assertEqual(bias.shape, (1, 17))
        self.assertTrue(np.isfinite(weights).all())
        np.testing.assert_array_equal(bias, np.zeros((1, 17)))


if __name__ == "__main__":
    unittest.main()
