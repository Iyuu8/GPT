import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from gpt import GPT


class GPTTrainTests(unittest.TestCase):
    def create_tiny_model(self) -> GPT:
        np.random.seed(701)
        return GPT(
            t=2,
            n=5,
            h=4,
            n_heads=2,
            dim=4,
            n_tranformer_blocks=1,
            vocab=7,
        )

    def test_one_epoch_updates_tiny_model_and_returns_losses_and_params(self) -> None:
        model = self.create_tiny_model()
        training_batches = [
            (
                np.array([[0, 1]], dtype=np.int64),
                np.array([[1, 2]], dtype=np.int64),
            ),
            (
                np.array([[3, 4]], dtype=np.int64),
                np.array([[4, 5]], dtype=np.int64),
            ),
        ]
        parameters_before = [parameter.copy() for parameter in model.params()]

        with redirect_stdout(io.StringIO()):
            trained_params, loss_history = model.train(
                training_batches,
                nb_epochs=1,
                print_epoch=10,
            )

        current_params = model.params()
        self.assertEqual(len(loss_history), 1)
        self.assertTrue(np.isfinite(loss_history[0]))
        self.assertGreater(loss_history[0], 0)
        self.assertEqual(len(trained_params), len(current_params))

        for index, (trained, current) in enumerate(zip(trained_params, current_params)):
            with self.subTest(parameter_index=index):
                self.assertIs(trained, current)
                self.assertEqual(trained.shape, current.shape)
                self.assertTrue(np.isfinite(trained).all())

        self.assertTrue(
            any(
                not np.array_equal(before, after)
                for before, after in zip(parameters_before, current_params)
            ),
            "at least one parameter should change after an optimizer step",
        )

    def test_zero_epochs_returns_current_parameters_without_training_loss(self) -> None:
        model = self.create_tiny_model()
        parameters_before = [parameter.copy() for parameter in model.params()]
        training_batches = [
            (
                np.array([[0, 1]], dtype=np.int64),
                np.array([[1, 2]], dtype=np.int64),
            )
        ]

        trained_params, loss_history = model.train(
            training_batches,
            nb_epochs=0,
        )

        self.assertEqual(loss_history, [])
        self.assertEqual(len(trained_params), len(parameters_before))
        for trained, before in zip(trained_params, parameters_before):
            np.testing.assert_array_equal(trained, before)


if __name__ == "__main__":
    unittest.main()
