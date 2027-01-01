import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.attention import attention_backward, attention_forward


def scalar_objective(inputs, w_q, w_k, w_v, w_o, upstream_gradient):
    output, _ = attention_forward(
        inputs, w_q, w_k, w_v, w_o, n_heads=2
    )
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


class AttentionBackwardTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2027)
        self.inputs = rng.normal(0.0, 0.4, size=(2, 3, 4))
        self.w_q = rng.normal(0.0, 0.3, size=(4, 4))
        self.w_k = rng.normal(0.0, 0.3, size=(4, 4))
        self.w_v = rng.normal(0.0, 0.3, size=(4, 4))
        self.w_o = rng.normal(0.0, 0.3, size=(4, 4))
        self.upstream_gradient = rng.normal(0.0, 0.5, size=(2, 3, 4))
        _, self.cache = attention_forward(
            self.inputs,
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_o,
            n_heads=2,
        )

    def test_returns_input_and_four_projection_gradients_with_expected_shapes(self) -> None:
        gradients = attention_backward(
            self.upstream_gradient,
            self.cache,
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_o,
        )

        self.assertEqual(len(gradients), 5)
        d_inputs, d_w_q, d_w_k, d_w_v, d_w_o = gradients
        self.assertEqual(d_inputs.shape, self.inputs.shape)
        self.assertEqual(d_w_q.shape, self.w_q.shape)
        self.assertEqual(d_w_k.shape, self.w_k.shape)
        self.assertEqual(d_w_v.shape, self.w_v.shape)
        self.assertEqual(d_w_o.shape, self.w_o.shape)
        self.assertTrue(all(np.isfinite(gradient).all() for gradient in gradients))

    def test_all_gradients_match_central_finite_differences(self) -> None:
        d_inputs, d_w_q, d_w_k, d_w_v, d_w_o = attention_backward(
            self.upstream_gradient,
            self.cache,
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_o,
        )
        objective = lambda: scalar_objective(
            self.inputs,
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_o,
            self.upstream_gradient,
        )

        numeric_d_inputs = central_difference(self.inputs, objective)
        numeric_d_w_q = central_difference(self.w_q, objective)
        numeric_d_w_k = central_difference(self.w_k, objective)
        numeric_d_w_v = central_difference(self.w_v, objective)
        numeric_d_w_o = central_difference(self.w_o, objective)

        np.testing.assert_allclose(d_inputs, numeric_d_inputs, rtol=3e-5, atol=3e-7)
        np.testing.assert_allclose(d_w_q, numeric_d_w_q, rtol=3e-5, atol=3e-7)
        np.testing.assert_allclose(d_w_k, numeric_d_w_k, rtol=3e-5, atol=3e-7)
        np.testing.assert_allclose(d_w_v, numeric_d_w_v, rtol=3e-5, atol=3e-7)
        np.testing.assert_allclose(d_w_o, numeric_d_w_o, rtol=3e-5, atol=3e-7)

    def test_first_position_loss_has_no_gradient_from_future_input_positions(self) -> None:
        upstream_gradient = np.zeros_like(self.inputs)
        upstream_gradient[:, 0, :] = np.array(
            [[0.7, -0.2, 0.4, 1.1], [-0.3, 0.8, 0.5, -0.6]]
        )

        d_inputs, _, _, _, _ = attention_backward(
            upstream_gradient,
            self.cache,
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_o,
        )

        np.testing.assert_allclose(d_inputs[:, 1:, :], 0.0, atol=1e-14)
        self.assertGreater(np.linalg.norm(d_inputs[:, 0, :]), 0.0)

    def test_backward_does_not_mutate_inputs_weights_upstream_or_cache(self) -> None:
        arrays = (
            self.inputs,
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_o,
            self.upstream_gradient,
            *self.cache,
        )
        before = tuple(array.copy() for array in arrays)

        attention_backward(
            self.upstream_gradient,
            self.cache,
            self.w_q,
            self.w_k,
            self.w_v,
            self.w_o,
        )

        for actual, expected in zip(arrays, before):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
