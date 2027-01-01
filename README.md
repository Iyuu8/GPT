# NumPy GPT

A small GPT-style language model implemented from scratch with NumPy. The project includes text preprocessing, vocabulary construction, dataset preparation, transformer training, checkpoint save/load, and text generation.

## Requirements

- Python 3.9 or later
- NumPy

## Setup

Run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell activation is unavailable, use the virtual environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Prepare the data

The raw training text is expected at `data/raw/input.txt`. Run the following in order from the repository root:

```powershell
python src\preprocessing.py
python src\tokenizer.py
python src\dataset.py
```

These commands:

1. Write normalized text to `data/processed/input.txt`.
2. Build `data/processed/vocabulary.json` from the processed text.
3. Split token IDs into training and validation sequences and save `data/processed/dataset.npz`.

The dataset uses a context length of 64 and an 85% training split by default. The tokenizer reserves delimiter IDs and `<unk>`; words omitted from its vocabulary are encoded as `<unk>`.

## Train

Ensure the checkpoint directory exists, then run:

```powershell
python -c "from pathlib import Path; Path('model').mkdir(exist_ok=True)"
python train.py
```

`train.py` loads the prepared dataset, creates a GPT with the defaults in `src/`, and trains for 7 epochs with a learning rate of `3e-4`. Adam uses `betas=(0.9, 0.999)` and `eps=1e-8` by default. The training method saves a NumPy checkpoint to `model/model.npz` after each epoch.

The default model uses 128-dimensional embeddings, 4 attention heads, a feedforward width of 512, and one transformer block. Its vocabulary size is configured by `V` in `src/embeddings.py`; keep that value consistent with the generated vocabulary.

## Generate text

After preparing the vocabulary and training a checkpoint, run:

```powershell
python generate.py
```

The script loads `model/model.npz` and `data/processed/vocabulary.json`, then generates text from the prompt configured in `generate.py` (currently `"the king is"`). Edit the prompt, token count, or temperature in that file to change generation settings.

## Tests

Run the complete test suite from the repository root:

```powershell
python -m unittest discover -s tests
```

To run one test module, for example:

```powershell
python -m unittest discover -s tests -p test_gpt_train.py
```

## Project layout

```text
data/
  raw/input.txt              Source text
  processed/                 Processed text, vocabulary, and dataset
src/
  attention.py               Single-head and multi-head attention
  dataset.py                 Dataset preparation and loading
  embeddings.py              Token embeddings
  feed_forward.py            Feedforward network
  gpt.py                     GPT model, training, evaluation, and checkpoints
  layer_norm.py              Layer normalization
  output_layer.py            Vocabulary probabilities and loss gradients
  positional_encoding.py     Positional encoding
  preprocessing.py           Raw text preprocessing
  tokenizer.py               Vocabulary, encoding, and decoding
  transformer_block.py       Transformer block
tests/                       Unit and gradient checks
train.py                     Training entry point
generate.py                  Text generation entry point
```
