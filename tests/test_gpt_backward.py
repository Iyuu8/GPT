import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.gpt import GPT


def mean_negative_log_likelihood(model, batch, targets):
    probabilities = model.gpt_forward(batch)[0]
    target_probabilities = np.take_along_axis(
        probabilities, targets[..., np.newaxis], axis=-1
    )
    return float(-np.log(target_probabilities).mean())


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


class GPTBackwardTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(907)
        self.model = GPT(
            t=3,
            n=5,
            h=4,
            n_heads=2,
            dim=4,
            n_tranformer_blocks=2,
            vocab=7,
        )
        self.batch = np.array([[0, 3, 3], [5, 1, 0]], dtype=np.int64)
        self.targets = np.array([[2, 4, 1], [6, 0, 3]], dtype=np.int64)

        self.model.embeddings = rng.normal(0.0, 0.3, size=(7, 4))
        self.model.pos_mat = rng.normal(0.0, 0.2, size=(3, 4))
        self.model.gamma = np.array([[1.1, 0.8, 1.3, 0.9]])
        self.model.beta = np.array([[0.1, -0.2, 0.05, 0.15]])
        self.model.W_out = rng.normal(0.0, 0.25, size=(4, 7))
        self.model.b_out = rng.normal(0.0, 0.1, size=(1, 7))

        for block in self.model.transformer_blocks:
            block.W_q = rng.normal(0.0, 0.2, size=(4, 4))
            block.W_k = rng.normal(0.0, 0.2, size=(4, 4))
            block.W_v = rng.normal(0.0, 0.2, size=(4, 4))
            block.W_o = rng.normal(0.0, 0.2, size=(4, 4))
            block.W1 = np.zeros((4, 5), dtype=np.float64)
            block.b1 = np.array([[1.0, -1.0, 0.7, -0.8, 1.3]])
            block.W2 = rng.normal(0.0, 0.2, size=(5, 4))
            block.b2 = rng.normal(0.0, 0.1, size=(1, 4))
            block.gamma1 = rng.normal(1.0, 0.1, size=(1, 4))
            block.beta1 = rng.normal(0.0, 0.1, size=(1, 4))

        (
            self.probabilities,
            self.output_cache,
            self.norm_cache,
            self.block_caches,
            _,
        ) = self.model.gpt_forward(self.batch)

    def test_backward_returns_finite_gradients_for_model_parameters(self) -> None:
        gradients = self.model.gpt_backward(
            self.output_cache,
            self.norm_cache,
            self.block_caches.copy(),
            self.batch,
            self.targets,
        )

        self.assertEqual(
            set(gradients),
            {
                "dW_output_layer",
                "db_output_layer",
                "dgamma",
                "dbeta",
                "grads_tranformer_blocks",
                "dpos_mat",
                "dembeddings",
            },
        )
        self.assertTrue(
            all(
                np.isfinite(gradient).all()
                for gradient in (
                    gradients["dW_output_layer"],
                    gradients["db_output_layer"],
                    gradients["dgamma"],
                    gradients["dbeta"],
                    gradients["dpos_mat"],
                    gradients["dembeddings"],
                )
            )
        )

    def test_backward_gradients_match_finite_differences_of_training_loss(self) -> None:
        gradients = self.model.gpt_backward(
            self.output_cache,
            self.norm_cache,
            self.block_caches.copy(),
            self.batch,
            self.targets,
        )
        objective = lambda: mean_negative_log_likelihood(
            self.model, self.batch, self.targets
        )

        numeric_output_weights = central_difference(self.model.W_out, objective)
        numeric_output_bias = central_difference(self.model.b_out, objective)
        numeric_gamma = central_difference(self.model.gamma, objective)
        numeric_beta = central_difference(self.model.beta, objective)
        numeric_positions = central_difference(self.model.pos_mat, objective)
        numeric_embeddings = central_difference(self.model.embeddings, objective)

        np.testing.assert_allclose(
            gradients["dW_output_layer"],
            numeric_output_weights,
            rtol=8e-4,
            atol=3e-6,
        )
        np.testing.assert_allclose(
            gradients["db_output_layer"],
            numeric_output_bias,
            rtol=8e-4,
            atol=3e-6,
        )
        np.testing.assert_allclose(gradients["dgamma"], numeric_gamma, rtol=8e-4, atol=3e-6)
        np.testing.assert_allclose(gradients["dbeta"], numeric_beta, rtol=8e-4, atol=3e-6)
        np.testing.assert_allclose(gradients["dpos_mat"], numeric_positions, rtol=8e-4, atol=3e-6)
        np.testing.assert_allclose(
            gradients["dembeddings"],
            numeric_embeddings,
            rtol=8e-4,
            atol=3e-6,
        )

        self.assertEqual(len(gradients["grads_tranformer_blocks"]), 2)
        for index, block in enumerate(reversed(self.model.transformer_blocks)):
            block_gradients = gradients["grads_tranformer_blocks"][index]
            for name in ("W_q", "W_k", "W_v", "W_o", "W1", "b1", "W2", "b2"):
                numeric_gradient = central_difference(
                    getattr(block, name),
                    objective,
                )
                np.testing.assert_allclose(
                    block_gradients[name],
                    numeric_gradient,
                    rtol=8e-4,
                    atol=3e-6,
                    err_msg=f"incorrect gradient for block {index} parameter {name}",
                )

            numeric_block_gamma = central_difference(block.gamma1, objective)
            numeric_block_beta = central_difference(block.beta1, objective)
            np.testing.assert_allclose(
                block_gradients["gamma1"] + block_gradients["gamma2"],
                numeric_block_gamma,
                rtol=8e-4,
                atol=3e-6,
            )
            np.testing.assert_allclose(
                block_gradients["beta1"] + block_gradients["beta2"],
                numeric_block_beta,
                rtol=8e-4,
                atol=3e-6,
            )

    def test_backward_preserves_forward_cache_order_and_contents(self) -> None:
        cache_list = list(self.block_caches)
        cache_list_before = [
            tuple(
                tuple(value.copy() for value in nested)
                if isinstance(nested, tuple)
                else nested.copy()
                for nested in cache
            )
            for cache in cache_list
        ]

        try:
            self.model.gpt_backward(
                self.output_cache,
                self.norm_cache,
                cache_list,
                self.batch,
                self.targets,
            )
        except (TypeError, ValueError):
            pass

        self.assertEqual(len(cache_list), len(cache_list_before))
        for actual_cache, expected_cache in zip(cache_list, cache_list_before):
            for actual, expected in zip(actual_cache, expected_cache):
                if isinstance(actual, tuple):
                    for actual_value, expected_value in zip(actual, expected):
                        np.testing.assert_array_equal(actual_value, expected_value)
                else:
                    np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
