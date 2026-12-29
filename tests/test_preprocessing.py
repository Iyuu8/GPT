import tempfile
import unittest
from pathlib import Path

from src.preprocessing import preprocess_file, preprocess_text


class PreprocessTextTests(unittest.TestCase):
    def test_applies_requested_character_transformations(self) -> None:
        text = "HELLO, WORLD! It's a-test? A\u2014B 123 #$%\nNext."

        self.assertEqual(
            preprocess_text(text),
            "hello world! it's a test? a b  \nnext.",
        )

    def test_keeps_low_frequency_words(self) -> None:
        text = "common " * 19 + "rare-word"

        self.assertEqual(
            preprocess_text(text),
            "common " * 19 + "rare word",
        )


class PreprocessFileTests(unittest.TestCase):
    def test_reads_input_and_writes_processed_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "raw.txt"
            output_path = directory / "processed" / "output.txt"
            input_path.write_text("common " * 19 + "rare-word", encoding="utf-8")

            result_path = preprocess_file(input_path, output_path)

            self.assertEqual(result_path, output_path)
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "common " * 19 + "rare word",
            )


if __name__ == "__main__":
    unittest.main()