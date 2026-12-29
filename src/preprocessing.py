from collections import Counter
import math
from pathlib import Path
import re
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "input.txt"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "input.txt"
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*", flags=re.UNICODE)
ALLOWED_PUNCTUATION = ".?!'"


def _clean_characters(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").lower()
    cleaned_characters = []

    for char in text:
        category = unicodedata.category(char)
        if category == "Pd" or char == "\u2212":
            cleaned_characters.append(" ")
        elif category.startswith("N"):
            continue
        elif char in " \n" or char in ALLOWED_PUNCTUATION:
            cleaned_characters.append(char)
        elif char.isalpha() or category.startswith("M"):
            cleaned_characters.append(char)

    return "".join(cleaned_characters)


def _find_rare_words(words: list[str], coverage: float) -> set[str]:
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be greater than 0 and at most 1")

    frequencies = Counter(words)
    if not frequencies:
        return set()

    target_occurrences = math.ceil(sum(frequencies.values()) * coverage)
    cumulative_occurrences = 0
    cutoff_frequency = 0

    for _, frequency in frequencies.most_common():
        cumulative_occurrences += frequency
        if cumulative_occurrences >= target_occurrences:
            cutoff_frequency = frequency
            break

    # Keep every word tied at the cutoff so equally frequent words are treated alike.
    return {
        word for word, frequency in frequencies.items()
        if frequency < cutoff_frequency
    }


def preprocess_text(text: str, rare_word_coverage: float = 0.95) -> str:
    """Clean text and replace words outside the selected coverage with <unk>."""
    cleaned_text = _clean_characters(text)
    words = WORD_PATTERN.findall(cleaned_text)
    rare_words = _find_rare_words(words, rare_word_coverage)

    return WORD_PATTERN.sub(
        lambda match: "<unk>" if match.group(0) in rare_words else match.group(0),
        cleaned_text,
    )


def preprocess_file(
    input_path: Path = RAW_PATH,
    output_path: Path = PROCESSED_PATH,
    rare_word_coverage: float = 0.95,
) -> Path:
    """Read, preprocess, and save a text file; return the output path."""
    text = input_path.read_text(encoding="utf-8-sig")
    processed_text = preprocess_text(text, rare_word_coverage)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(processed_text, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    output_path = preprocess_file()
    print(f"Preprocessed text saved to: {output_path}")