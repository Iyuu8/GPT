import numpy as np 


# the size of the vocab and the embedding dimension 

V = 4956 #vocab 
D = 128 # embedding dim 

# the embedding is of shape (V, D) 

def init_emdding(vocab_size=V, dim=D): 
    return (np.random.randn(vocab_size,dim) * 0.02) 

def transform_embedding(embeddings,batch) : 
    # the batch is of shape (B, T) where B is its size and T is the context size 
    # we replace each id in the batch with its resepctive embedded vector 

    return embeddings[batch]