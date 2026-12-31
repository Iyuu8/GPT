import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.attention import H
from src.feed_forward import N, fnn, init_weights_fnn, relu


class InitWeightsFnnTests(unittest.TestCase):
    def test_custom_dimensions_match_two_layer_network_contract(self) -> None:
        weights = init_weights_fnn(h=7, n=19)

        self.assertEqual(len(weights), 4)
        w1, b1, w2, b2 = weights
        self.assertEqual(w1.shape, (7, 19))
        self.assertEqual(b1.shape, (1, 19))
        self.assertEqual(w2.shape, (19, 7))
        self.assertEqual(b2.shape, (1, 7))
        self.assertTrue(all(np.isfinite(weight).all() for weight in weights))
        np.testing.assert_array_equal(b1, np.zeros((1, 19)))
        np.testing.assert_array_equal(b2, np.zeros((1, 7)))

    def test_default_dimensions_match_attention_hidden_width_and_fnn_width(self) -> None:
        w1, b1, w2, b2 = init_weights_fnn()

        self.assertEqual(w1.shape, (H, N))
        self.assertEqual(b1.shape, (1, N))
        self.assertEqual(w2.shape, (N, H))
        self.assertEqual(b2.shape, (1, H))


class ReluTests(unittest.TestCase):
    def test_maps_negative_and_zero_values_to_zero_and_preserves_positive_values(self) -> None:
        values = np.array(
            [
                [[-3.5, 0.0, 2.25], [7.0, -0.125, 0.0]],
                [[0.001, -100.0, 4.0], [-9.0, 3.0, -2.0]],
            ],
            dtype=np.float64,
        )

        activated = relu(values)

        self.assertEqual(activated.shape, values.shape)
        self.assertEqual(activated.dtype, values.dtype)
        np.testing.assert_array_equal(
            activated,
            np.array(
                [
                    [[0.0, 0.0, 2.25], [7.0, 0.0, 0.0]],
                    [[0.001, 0.0, 4.0], [0.0, 3.0, 0.0]],
                ]
            ),
        )

    def test_relu_does_not_change_its_input(self) -> None:
        values = np.array([-2.0, 0.0, 1.0, 3.0])
        before = values.copy()

        relu(values)

        np.testing.assert_array_equal(values, before)


class FnnTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = np.array(
            [
                [[1.0, 2.0], [-1.0, 1.0]],
                [[2.0, 0.0], [0.0, -1.0]],
            ],
            dtype=np.float64,
        )
        self.weights = (
            np.array([[1.0, -1.0, 2.0], [2.0, 1.0, -1.0]]),
            np.array([[-1.0, 0.0, 1.0]]),
            np.array([[1.0, 2.0], [-1.0, 1.0], [0.5, -2.0]]),
            np.array([[3.0, -1.0]]),
        )

    def test_computes_two_layer_relu_network_for_every_batch_and_time_step(self) -> None:
        inputs_before = self.inputs.copy()
        weights_before = tuple(weight.copy() for weight in self.weights)

        output, cache = fnn(self.inputs, self.weights)

        expected_z = np.array(
            [
                [[4.0, 1.0, 1.0], [0.0, 2.0, -2.0]],
                [[1.0, -2.0, 5.0], [-3.0, -1.0, 2.0]],
            ]
        )
        expected_activations = np.array(
            [
                [[4.0, 1.0, 1.0], [0.0, 2.0, 0.0]],
                [[1.0, 0.0, 5.0], [0.0, 0.0, 2.0]],
            ]
        )
        expected_output = np.array(
            [
                [[6.5, 6.0], [1.0, 1.0]],
                [[6.5, -9.0], [4.0, -5.0]],
            ]
        )

        self.assertEqual(output.shape, (2, 2, 2))
        np.testing.assert_array_equal(output, expected_output)
        self.assertEqual(len(cache), 3)
        np.testing.assert_array_equal(cache[0], self.inputs)
        np.testing.assert_array_equal(cache[1], expected_z)
        np.testing.assert_array_equal(cache[2], expected_activations)
        np.testing.assert_array_equal(self.inputs, inputs_before)
        for weight, before in zip(self.weights, weights_before):
            np.testing.assert_array_equal(weight, before)

    def test_biases_apply_across_batches_and_time_positions(self) -> None:
        inputs = np.zeros((3, 4, 2), dtype=np.float64)
        w1 = np.zeros((2, 3))
        b1 = np.array([[2.0, -3.0, 0.5]])
        w2 = np.array([[1.0, -2.0], [4.0, 8.0], [-2.0, 6.0]])
        b2 = np.array([[7.0, -5.0]])

        output, cache = fnn(inputs, (w1, b1, w2, b2))

        expected_single = np.array([2.0, 0.0, 0.5]) @ w2 + b2[0]
        self.assertEqual(output.shape, (3, 4, 2))
        np.testing.assert_allclose(
            output,
            np.broadcast_to(expected_single, (3, 4, 2)),
        )
        np.testing.assert_array_equal(
            cache[1],
            np.broadcast_to(b1, (3, 4, 3)),
        )
        np.testing.assert_array_equal(
            cache[2],
            np.broadcast_to(np.array([2.0, 0.0, 0.5]), (3, 4, 3)),
        )

    def test_single_position_input_retains_batch_time_and_output_dimensions(self) -> None:
        inputs = np.array([[[3.0, -2.0]], [[-1.0, 4.0]]])
        w1 = np.array([[1.0, -1.0], [2.0, 0.5]])
        b1 = np.array([[0.0, 1.0]])
        w2 = np.array([[2.0, -3.0, 1.0], [4.0, 0.0, -2.0]])
        b2 = np.array([[0.5, 1.5, -1.0]])

        output, _ = fnn(inputs, (w1, b1, w2, b2))

        self.assertEqual(output.shape, (2, 1, 3))
        self.assertTrue(np.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
