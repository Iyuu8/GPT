import numpy as np
from src.dataset import T
from src.embeddings import D
from src.embeddings import transform_embedding

# the matrix of vectors of positions of shape (T,D) one vector of the length of the embbedding for each position ( token in the text )
def init_positional_encoding(context_size = T, dim=D) : 
    return (np.random.randn(context_size,dim)*0.02)

def pos_encode(batch, pos_matrix, embeddings) : # this function actually does both embeddings and positional encoding
    return transform_embedding(embeddings, batch) + pos_matrix[:batch.shape[1]]

def pos_encode_backward(dX, batch, pos_mat, embeddings):
    # dX: (B, T, D), batch: (B, T)
    dP = np.zeros_like(pos_mat)            # (T_max, D)
    dP[:batch.shape[1]] = dX.sum(axis=0)   # sum over the batch

    dE = np.zeros_like(embeddings)         # (vocab_size, D)
    np.add.at(dE, batch, dX)               # add each token's gradient to its word's row

    return dP, dE


def pos_encode_backward(dX, batch, pos_mat, embeddings):
    # dX: (B, T, D), batch: (B, T)
    dP = np.zeros_like(pos_mat)            # (T_max, D)
    dP[:batch.shape[1]] = dX.sum(axis=0)   # sum over the batch

    dE = np.zeros_like(embeddings)         # (vocab_size, D)
    np.add.at(dE, batch, dX)               # add each token's gradient to its word's row

    return dP, dE