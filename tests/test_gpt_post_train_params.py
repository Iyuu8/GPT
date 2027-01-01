import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.gpt import GPT


def expected_parameter_attributes(model):
    attributes = [
        (model, "W_out"),
        (model, "b_out"),
        (model, "gamma"),
        (model, "beta"),
    ]
    block_parameter_names = (
        "W_q",
        "W_k",
        "W_v",
        "W_o",
        "W2",
        "b2",
        "gamma2",
        "beta2",
        "W1",
        "b1",
        "gamma1",
        "beta1",
    )
    for block in reversed(model.transformer_blocks):
        attributes.extend((block, name) for name in block_parameter_names)
    attributes.extend(((model, "pos_mat"), (model, "embeddings")))
    return attributes


class SetParametersPostTrainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = GPT(
            t=3,
            n=5,
            h=4,
            n_heads=2,
            dim=4,
            n_tranformer_blocks=2,
            vocab=7,
        )

    def test_assigns_every_optimizer_parameter_in_gpt_params_order(self) -> None:
        attributes = expected_parameter_attributes(self.model)
        trained_params = [
            np.full_like(getattr(owner, name), fill_value=index + 1.25)
            for index, (owner, name) in enumerate(attributes)
        ]

        self.model._set_params_post_train(trained_params)

        self.assertEqual(len(attributes), len(trained_params))
        for expected, (owner, name) in zip(trained_params, attributes):
            with self.subTest(parameter=name, owner=type(owner).__name__):
                np.testing.assert_array_equal(getattr(owner, name), expected)

    def test_matches_the_exact_order_used_by_gpt_and_transformer_params(self) -> None:
        attributes = expected_parameter_attributes(self.model)
        expected_arrays = [getattr(owner, name) for owner, name in attributes]

        actual_arrays = self.model.params()

        self.assertEqual(len(actual_arrays), len(expected_arrays))
        for index, (actual, expected) in enumerate(zip(actual_arrays, expected_arrays)):
            with self.subTest(index=index):
                self.assertIs(actual, expected)

    def test_rejects_wrong_count_before_changing_any_parameter(self) -> None:
        before = [
            getattr(owner, name).copy()
            for owner, name in expected_parameter_attributes(self.model)
        ]
        invalid_params = self.model.params()[:-1]

        with self.assertRaises(ValueError):
            self.model._set_params_post_train(invalid_params)

        for expected, (owner, name) in zip(
            before, expected_parameter_attributes(self.model)
        ):
            np.testing.assert_array_equal(getattr(owner, name), expected)

    def test_rejects_wrong_shape_before_changing_any_parameter(self) -> None:
        attributes = expected_parameter_attributes(self.model)
        invalid_params = [parameter.copy() for parameter in self.model.params()]
        invalid_params[6] = np.zeros((1, 1))
        before = [
            getattr(owner, name).copy() for owner, name in attributes
        ]

        with self.assertRaises(ValueError):
            self.model._set_params_post_train(invalid_params)

        for expected, (owner, name) in zip(before, attributes):
            np.testing.assert_array_equal(getattr(owner, name), expected)


if __name__ == "__main__":
    unittest.main()
