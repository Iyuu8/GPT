from src.gpt import GPT
from src.dataset import load_dataset

train_data, val_data = load_dataset()
model = GPT()
model.train(train_data, nb_epochs=7, lr=3e-4, data_val=val_data)