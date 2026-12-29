from pathlib import Path
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "input.txt"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "input.txt"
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


def preprocess_text(text: str) -> str:
    """Apply the configured character-level text transformations."""
    return _clean_characters(text)


def preprocess_file(
    input_path: Path = RAW_PATH,
    output_path: Path = PROCESSED_PATH,
) -> Path:
    """Read, preprocess, and save a text file; return the output path."""
    text = input_path.read_text(encoding="utf-8-sig")
    processed_text = preprocess_text(text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(processed_text, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    output_path = preprocess_file()
    print(f"Preprocessed text saved to: {output_path}")