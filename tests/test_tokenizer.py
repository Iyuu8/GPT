import unittest

import numpy as np

from src.tokenizer import decode, encode


class EncodeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = {
            "<unk>": 0,
            "hello": 1,
            "world": 2,
            "!": 3,
            "?": 4,
            ".": 5,
            "\n": 6,
        }

    def test_encodes_words_and_delimiters_as_a_row_of_int64_ids(self) -> None:
        encoded = encode("hello world!", self.vocab)

        self.assertIsInstance(encoded, np.ndarray)
        self.assertEqual(encoded.dtype, np.dtype(np.int64))
        self.assertEqual(encoded.shape, (1, 3))
        np.testing.assert_array_equal(encoded, np.array([[1, 2, 3]], dtype=np.int64))

    def test_uses_unknown_id_for_words_not_in_vocabulary(self) -> None:
        encoded = encode("hello mystery?", self.vocab)

        np.testing.assert_array_equal(encoded, np.array([[1, 0, 4]], dtype=np.int64))

    def test_handles_repeated_spaces_and_consecutive_punctuation(self) -> None:
        encoded = encode("  hello!!   world??  ", self.vocab)

        np.testing.assert_array_equal(
            encoded,
            np.array([[1, 3, 3, 2, 4, 4]], dtype=np.int64),
        )

    def test_encodes_unknown_words_across_line_breaks(self) -> None:
        encoded = encode("hello?mystery!\nworld.", self.vocab)

        np.testing.assert_array_equal(
            encoded,
            np.array([[1, 4, 0, 3, 6, 2, 5]], dtype=np.int64),
        )

    def test_empty_text_encodes_to_an_empty_row(self) -> None:
        encoded = encode("", self.vocab)

        self.assertEqual(encoded.shape, (1, 0))
        self.assertEqual(encoded.dtype, np.dtype(np.int64))


class DecodeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab_reversed = {
            0: "hello",
            1: "world",
            2: "!",
            3: "\n",
        }

    def test_decodes_words_with_spaces_and_attached_punctuation(self) -> None:
        encoded = np.array([[0, 1, 2, 3]], dtype=np.int64)

        self.assertEqual(decode(encoded, self.vocab_reversed), "hello world!\n")

    def test_encode_decode_dialogue_with_contraction_and_unknown_word(self) -> None:
        text = "all resolved! we know't? mystery.\n"
        vocab = {
            "<unk>": 0,
            "all": 1,
            "resolved": 2,
            "!": 3,
            "we": 4,
            "know't": 5,
            "?": 6,
            ".": 7,
            "\n": 8,
        }
        vocab_reversed = {token_id: token for token, token_id in vocab.items()}

        encoded = encode(text, vocab)

        np.testing.assert_array_equal(
            encoded,
            np.array([[1, 2, 3, 4, 5, 6, 0, 7, 8]], dtype=np.int64),
        )
        self.assertEqual(
            decode(encoded, vocab_reversed),
            "all resolved! we know't? <unk>.\n",
        )

    def test_empty_vector_decodes_to_empty_text(self) -> None:
        self.assertEqual(decode(np.array([], dtype=np.int64), self.vocab_reversed), "")


if __name__ == "__main__":
    unittest.main()
