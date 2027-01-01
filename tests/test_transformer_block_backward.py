import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.transformer_block import TransformerBlock


def scalar_objective(block, inputs, upstream_gradient):
    output, _ = block.block_forward(inputs)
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


class TransformerBlockBackwardTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(413)
        self.block = TransformerBlock(n=5, h=4, n_heads=2, dim=4)
        self.inputs = rng.normal(0.0, 0.5, size=(2, 3, 4))
        self.upstream_gradient = rng.normal(0.0, 0.4, size=(2, 3, 4))

        self.block.W_q = rng.normal(0.0, 0.25, size=(4, 4))
        self.block.W_k = rng.normal(0.0, 0.25, size=(4, 4))
        self.block.W_v = rng.normal(0.0, 0.25, size=(4, 4))
        self.block.W_o = rng.normal(0.0, 0.25, size=(4, 4))
        # Biases keep ReLU gates away from zero during numerical perturbations.
        self.block.W1 = np.zeros((4, 5), dtype=np.float64)
        self.block.b1 = np.array([[1.0, -1.0, 0.7, -0.8, 1.3]])
        self.block.W2 = rng.normal(0.0, 0.25, size=(5, 4))
        self.block.b2 = rng.normal(0.0, 0.1, size=(1, 4))
        self.block.gamma1 = np.array([[1.1, 0.8, 1.3, 0.9]])
        self.block.beta1 = np.array([[0.1, -0.2, 0.05, 0.15]])

        _, self.cache = self.block.block_forward(self.inputs)

    def test_returns_input_gradient_and_all_parameter_gradient_keys(self) -> None:
        d_inputs, gradients = self.block.block_backward(
            self.upstream_gradient, self.cache
        )

        expected_keys = {
            "W_q", "W_k", "W_v", "W_o",
            "W1", "b1", "W2", "b2",
            "gamma1", "beta1", "gamma2", "beta2",
        }
        self.assertEqual(d_inputs.shape, self.inputs.shape)
        self.assertEqual(set(gradients), expected_keys)
        self.assertTrue(np.isfinite(d_inputs).all())
        self.assertTrue(all(np.isfinite(value).all() for value in gradients.values()))

        expected_shapes = {
            "W_q": self.block.W_q.shape,
            "W_k": self.block.W_k.shape,
            "W_v": self.block.W_v.shape,
            "W_o": self.block.W_o.shape,
            "W1": self.block.W1.shape,
            "b1": self.block.b1.shape,
            "W2": self.block.W2.shape,
            "b2": self.block.b2.shape,
            "gamma1": self.block.gamma1.shape,
            "beta1": self.block.beta1.shape,
            "gamma2": self.block.gamma1.shape,
            "beta2": self.block.beta1.shape,
        }
        for name, shape in expected_shapes.items():
            self.assertEqual(gradients[name].shape, shape, name)

    def test_input_and_parameter_gradients_match_finite_differences(self) -> None:
        d_inputs, gradients = self.block.block_backward(
            self.upstream_gradient, self.cache
        )
        objective = lambda: scalar_objective(
            self.block, self.inputs, self.upstream_gradient
        )

        numeric_d_inputs = central_difference(self.inputs, objective)
        np.testing.assert_allclose(d_inputs, numeric_d_inputs, rtol=5e-4, atol=2e-6)

        parameter_names = (
            "W_q", "W_k", "W_v", "W_o", "W1", "b1", "W2", "b2"
        )
        for name in parameter_names:
            with self.subTest(parameter=name):
                numeric_gradient = central_difference(
                    getattr(self.block, name),
                    objective,
                )
                np.testing.assert_allclose(
                    gradients[name],
                    numeric_gradient,
                    rtol=5e-4,
                    atol=2e-6,
                )

        numeric_gamma = central_difference(self.block.gamma1, objective)
        numeric_beta = central_difference(self.block.beta1, objective)
        np.testing.assert_allclose(
            gradients["gamma1"] + gradients["gamma2"],
            numeric_gamma,
            rtol=5e-4,
            atol=2e-6,
        )
        np.testing.assert_allclose(
            gradients["beta1"] + gradients["beta2"],
            numeric_beta,
            rtol=5e-4,
            atol=2e-6,
        )

    def test_backward_does_not_mutate_upstream_gradient_or_forward_cache(self) -> None:
        upstream_before = self.upstream_gradient.copy()
        cache_before = tuple(
            tuple(value.copy() for value in nested)
            if isinstance(nested, tuple)
            else nested.copy()
            for nested in self.cache
        )

        self.block.block_backward(self.upstream_gradient, self.cache)

        np.testing.assert_array_equal(self.upstream_gradient, upstream_before)
        for actual, expected in zip(self.cache, cache_before):
            if isinstance(actual, tuple):
                for actual_value, expected_value in zip(actual, expected):
                    np.testing.assert_array_equal(actual_value, expected_value)
            else:
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
