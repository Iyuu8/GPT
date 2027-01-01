from collections import Counter
import json
import re
import numpy as np

TOKEN_SPLIT_PATTERN = re.compile(r"[ !?.\n]+")


def _iter_words(lines):
    for line in lines:
        yield from (word for word in TOKEN_SPLIT_PATTERN.split(line) if word)


def _get_rare_words(coverage: float = 0.95) -> set[str]:
    """Return tokenized words outside the requested cumulative frequency coverage."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be greater than 0 and at most 1")

    frequencies = Counter()
    with open("./data/processed/input.txt", "r", encoding="utf-8") as file:
        frequencies.update(word for word in _iter_words(file) if word != "<unk>")

    total_occurrences = sum(frequencies.values())
    if not total_occurrences:
        return set()

    target_occurrences = total_occurrences * coverage
    cumulative_occurrences = 0
    cutoff_frequency = 0

    for _, frequency in frequencies.most_common():
        cumulative_occurrences += frequency
        if cumulative_occurrences >= target_occurrences:
            cutoff_frequency = frequency
            break

    return {
        word for word, frequency in frequencies.items()
        if frequency < cutoff_frequency
    }

def _keep_word_appostrophe(word) : 
    if word[0] != "'" and word[-1] != "'" : return True 
    words_to_keep = ["'tis","'twas","'em","'s","o'","i'"]
    if word not in words_to_keep : return False 
    return True

def build_vocab():

    rare_words = _get_rare_words()
    vocab =  {}
    delimiters = ["!","?",".","\n"]
    i = 0 
    for delim in delimiters : 
        vocab[delim] = i 
        i = i+1 
    with open("./data/processed/input.txt", "r", encoding="utf-8") as file:
        for word in _iter_words(file):
            if word not in vocab and word not in rare_words and _keep_word_appostrophe(word):
                vocab[word] = i
                i = i+1  
            
    with open("./data/processed/vocabulary.json", "w", encoding="utf-8") as file:
        json.dump(vocab, file, indent=4, ensure_ascii=False)


def encode(text,vocab) : 
    vector = []
    tokens = [t for t in re.split(r"([!?.\n])| ", text) if t]

    for token in tokens : 
        id = vocab[token] if token in vocab else vocab["<unk>"]
        vector.append(id)

    return np.array(vector,dtype=np.int64).reshape(1,-1)

def decode(vector, vocab_reversed):
    text = ""
    add_no_space = ["?", ".", "!", "\n"]

    for id in np.ravel(vector):
        token = vocab_reversed[int(id)]
        no_space = text == "" or text.endswith("\n") or token in add_no_space
        text += token if no_space else " " + token

    return text
    
            


if __name__ == "__main__":
    build_vocab()