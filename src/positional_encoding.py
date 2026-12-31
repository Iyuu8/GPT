import numpy as np
from dataset import T
from embeddings import D
from embeddings import transform_embedding

# the matrix of vectors of positions of shape (T,D) one vector of the length of the embbedding for each position ( token in the text )
def init_positional_encoding(context_size = T, dim=D) : 
    return (np.random.randn(context_size,dim)*0.02)

def pos_encode(batch, pos_matrix, embeddings) : # this function actually does both embeddings and positional encoding
    return transform_embedding(embeddings,batch) + pos_matrix

