import numpy as np 
from src.tokenizer import encode
import json

# context and batch size 

T  = 64 # context 
B = 32 # batch 

def prepare_training_test_set(ratio=0.85) : 
    all_data = []
    with open("./data/processed/vocabulary.json", "r", encoding="utf-8") as file_json:
        vocab = json.load(file_json)
        with open("./data/processed/input.txt", "r", encoding="utf-8") as file:
            for line in file : 
                vector = encode(line,vocab).flatten()
                all_data.extend(vector)

    cutoff = int(len(all_data) * ratio) 
    all_data = np.array(all_data)
    train, test = all_data[:cutoff], all_data[cutoff:]

    # for training 

    x_train = train[:-1]
    y_train = train[1:]
    n_batches_train = len(x_train) // T 
    x_train = x_train[:n_batches_train * T].reshape(n_batches_train, T)
    y_train = y_train[:n_batches_train * T].reshape(n_batches_train, T)

    # for testing 

    x_test = test[:-1]
    y_test = test[1:]
    n_batches_test = len(x_test) // T 
    x_test = x_test[:n_batches_test * T].reshape(n_batches_test, T)
    y_test = y_test[:n_batches_test * T].reshape(n_batches_test, T)

    return x_train, y_train, x_test, y_test


# the function that loads the dataset from the disk
def load_dataset(B=32, path="./data/processed/dataset.npz"):
    with np.load(path) as d:
        def batches(x, y):
            return [(x[i:i+B], y[i:i+B]) for i in range(0, len(x), B)]

        train = batches(d["x_train"], d["y_train"])
        test = batches(d["x_test"], d["y_test"])

    return train, test


if __name__ == "__main__":
    x_train, y_train, x_test, y_test = prepare_training_test_set()

    np.savez("./data/processed/dataset.npz",x_train=x_train, y_train=y_train,x_test=x_test, y_test=y_test)

