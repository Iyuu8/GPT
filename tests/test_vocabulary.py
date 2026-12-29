from collections import Counter
import json
import os
import re
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from src.tokenizer import build_vocab


RESERVED_TOKENS = ["!", "?", ".", "\n", "<unk>"]
TOKEN_SPLIT_PATTERN = re.compile(r"[ !?.\n]+")
APOSTROPHE_TOKENS_TO_KEEP = {"'tis", "'twas", "'em", "'s", "o'", "i'"}


@contextmanager
def temporary_working_directory(path: Path):
    previous_directory = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous_directory)


class BuildVocabularyTests(unittest.TestCase):
    def build_vocab_from_text(self, text: str) -> dict[str, int]:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            processed_directory = root / "data" / "processed"
            processed_directory.mkdir(parents=True)
            (processed_directory / "input.txt").write_text(text, encoding="utf-8")

            with temporary_working_directory(root):
                build_vocab()
                with (processed_directory / "vocabulary.json").open(
                    encoding="utf-8"
                ) as vocabulary_file:
                    return json.load(vocabulary_file)

    def test_build_vocab_reserves_delimiters_and_keeps_first_seen_order(self) -> None:
        vocabulary = self.build_vocab_from_text(
            "hello world! hello? can't world.\nnext line 'tis 'hello hello'"
        )

        self.assertEqual(
            vocabulary,
            {
                "!": 0,
                "?": 1,
                ".": 2,
                "\n": 3,
                "<unk>": 4,
                "hello": 5,
                "world": 6,
                "can't": 7,
                "next": 8,
                "line": 9,
                "'tis": 10,
            },
        )

    def test_build_vocab_filters_words_outside_95_percent_coverage(self) -> None:
        text = "common " * 18 + "medium medium steady steady rare"

        vocabulary = self.build_vocab_from_text(text)

        self.assertEqual(
            vocabulary,
            {
                "!": 0,
                "?": 1,
                ".": 2,
                "\n": 3,
                "<unk>": 4,
                "common": 5,
                "medium": 6,
                "steady": 7,
            },
        )

class GeneratedVocabularyValidationTests(unittest.TestCase):
    def test_generated_json_matches_build_vocab_specification(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        input_path = project_root / "data" / "processed" / "input.txt"
        vocabulary_path = project_root / "data" / "processed" / "vocabulary.json"

        with input_path.open(encoding="utf-8") as input_file:
            tokens = [
                word
                for line in input_file
                for word in TOKEN_SPLIT_PATTERN.split(line)
                if word
            ]

        frequencies = Counter(word for word in tokens if word != "<unk>")
        total_occurrences = sum(frequencies.values())
        rare_words = set()
        if total_occurrences:
            target_occurrences = total_occurrences * 0.95
            cumulative_occurrences = 0
            cutoff_frequency = 0

            for _, frequency in frequencies.most_common():
                cumulative_occurrences += frequency
                if cumulative_occurrences >= target_occurrences:
                    cutoff_frequency = frequency
                    break

            rare_words = {
                word
                for word, frequency in frequencies.items()
                if frequency < cutoff_frequency
            }

        expected_vocabulary = {
            token: index for index, token in enumerate(RESERVED_TOKENS)
        }
        for word in tokens:
            keeps_apostrophe = (
                (word[0] != "'" and word[-1] != "'")
                or word in APOSTROPHE_TOKENS_TO_KEEP
            )
            if (
                word not in expected_vocabulary
                and word not in rare_words
                and keeps_apostrophe
            ):
                expected_vocabulary[word] = len(expected_vocabulary)

        with vocabulary_path.open(encoding="utf-8") as vocabulary_file:
            actual_vocabulary = json.load(vocabulary_file)

        self.assertEqual(actual_vocabulary, expected_vocabulary)
        self.assertEqual(
            list(actual_vocabulary.values()),
            list(range(len(actual_vocabulary))),
        )


if __name__ == "__main__":
    unittest.main()