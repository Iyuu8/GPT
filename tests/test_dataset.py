import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SOURCE_DIRECTORY = str(Path(__file__).resolve().parents[1] / "src")
if SOURCE_DIRECTORY not in sys.path:
    sys.path.insert(0, SOURCE_DIRECTORY)

from src.dataset import B, T, prepare_training_test_set


@contextmanager
def temporary_working_directory(path: Path):
    previous_directory = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous_directory)


def write_dataset(root: Path, text: str, vocabulary: dict[str, int]) -> None:
    processed_directory = root / "data" / "processed"
    processed_directory.mkdir(parents=True, exist_ok=True)
    (processed_directory / "input.txt").write_text(text, encoding="utf-8")
    (processed_directory / "vocabulary.json").write_text(
        json.dumps(vocabulary),
        encoding="utf-8",
    )


def batch_group_sizes(sequence_count: int) -> list[int]:
    return [
        min(B, sequence_count - start)
        for start in range(0, sequence_count, B)
    ]


class PrepareTrainingTestSetTests(unittest.TestCase):
    def test_large_multiline_input_preserves_split_shift_and_batch_shapes(self) -> None:
        word_type_count = 97
        word_count = 15_000
        line_width = 73
        newline_id = word_type_count
        token_ids = np.arange(word_count, dtype=np.int64) % word_type_count
        vocabulary = {
            f"w{word_id:03d}": word_id for word_id in range(word_type_count)
        }
        vocabulary["\n"] = newline_id
        vocabulary["<unk>"] = word_type_count + 1

        input_lines = []
        expected_stream = []
        for start in range(0, word_count, line_width):
            end = min(start + line_width, word_count)
            line_tokens = [
                f"w{word_id:03d}" for word_id in token_ids[start:end]
            ]
            has_newline = end < word_count
            input_lines.append(" ".join(line_tokens) + ("\n" if has_newline else ""))
            expected_stream.extend(token_ids[start:end])
            if has_newline:
                expected_stream.append(newline_id)
        expected_stream = np.asarray(expected_stream, dtype=np.int64)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            write_dataset(root, "".join(input_lines), vocabulary)

            with temporary_working_directory(root):
                train_batches, test_batches = prepare_training_test_set(ratio=0.83)

        cutoff = int(len(expected_stream) * 0.83)
        train_sequence_count = (cutoff - 1) // T
        test_length = len(expected_stream) - cutoff
        test_sequence_count = (test_length - 1) // T
        train_value_count = train_sequence_count * T
        test_value_count = test_sequence_count * T

        expected_train_x = expected_stream[:train_value_count].reshape(
            train_sequence_count, T
        )
        expected_train_y = expected_stream[1 : train_value_count + 1].reshape(
            train_sequence_count, T
        )
        expected_test_x = expected_stream[
            cutoff : cutoff + test_value_count
        ].reshape(test_sequence_count, T)
        expected_test_y = expected_stream[
            cutoff + 1 : cutoff + test_value_count + 1
        ].reshape(test_sequence_count, T)

        self.assertEqual(
            [x.shape[0] for x, _ in train_batches],
            batch_group_sizes(train_sequence_count),
        )
        self.assertEqual(
            [x.shape[0] for x, _ in test_batches],
            batch_group_sizes(test_sequence_count),
        )
        self.assertTrue(
            all(x.shape == y.shape and x.shape[1] == T for x, y in train_batches)
        )
        self.assertTrue(
            all(x.shape == y.shape and x.shape[1] == T for x, y in test_batches)
        )

        actual_train_x = np.concatenate([x for x, _ in train_batches], axis=0)
        actual_train_y = np.concatenate([y for _, y in train_batches], axis=0)
        actual_test_x = np.concatenate([x for x, _ in test_batches], axis=0)
        actual_test_y = np.concatenate([y for _, y in test_batches], axis=0)
        np.testing.assert_array_equal(actual_train_x, expected_train_x)
        np.testing.assert_array_equal(actual_train_y, expected_train_y)
        np.testing.assert_array_equal(actual_test_x, expected_test_x)
        np.testing.assert_array_equal(actual_test_y, expected_test_y)

    def test_exact_context_boundary_produces_one_sequence_per_split(self) -> None:
        token_ids = np.arange(130, dtype=np.int64) % 17
        vocabulary = {
            f"w{word_id:02d}": word_id for word_id in range(17)
        }
        vocabulary["<unk>"] = 17
        text = " ".join(f"w{word_id:02d}" for word_id in token_ids)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            write_dataset(root, text, vocabulary)

            with temporary_working_directory(root):
                train_batches, test_batches = prepare_training_test_set(ratio=0.5)

        self.assertEqual(len(train_batches), 1)
        self.assertEqual(len(test_batches), 1)
        self.assertEqual(train_batches[0][0].shape, (1, T))
        self.assertEqual(test_batches[0][0].shape, (1, T))
        np.testing.assert_array_equal(train_batches[0][0], token_ids[:T].reshape(1, T))
        np.testing.assert_array_equal(train_batches[0][1], token_ids[1 : T + 1].reshape(1, T))
        np.testing.assert_array_equal(test_batches[0][0], token_ids[65:129].reshape(1, T))
        np.testing.assert_array_equal(test_batches[0][1], token_ids[66:130].reshape(1, T))

    def test_data_shorter_than_context_returns_no_batches(self) -> None:
        token_ids = np.arange(127, dtype=np.int64) % 11
        vocabulary = {
            f"w{word_id:02d}": word_id for word_id in range(11)
        }
        vocabulary["<unk>"] = 11
        text = " ".join(f"w{word_id:02d}" for word_id in token_ids)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            write_dataset(root, text, vocabulary)

            with temporary_working_directory(root):
                train_batches, test_batches = prepare_training_test_set(ratio=0.5)

        self.assertEqual(train_batches, [])
        self.assertEqual(test_batches, [])


if __name__ == "__main__":
    unittest.main()
