import json
import numpy as np
from src.gpt import GPT         
from src.tokenizer import encode, decode
from src.dataset import T

def generate(model, prompt, vocab, n_tokens=50, temperature=0.8):
    id_to_word = {i: w for w, i in vocab.items()}
    ids = [int(i) for i in np.ravel(encode(prompt, vocab))]

    for _ in range(n_tokens):
        context = np.array(ids[-T:]).reshape(1, -1)     # last T tokens at most
        probs = model.gpt_forward(context)[0][0, -1]    # last position, (V,)

        p = probs.astype(np.float64) ** (1 / temperature)
        p[vocab["<unk>"]] = 0                           # never generate <unk>
        p /= p.sum()

        ids.append(int(np.random.choice(len(p), p=p)))  # sample one token

    return decode(ids, id_to_word)

if __name__ == "__main__":
    with open("./data/processed/vocabulary.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)

    model = GPT()
    model.load("./model/model.npz")
    print(generate(model, "the king is", vocab))