import numpy as np 

from attention import H, softmax
from embeddings import V 

def init_output_weights(h=H,vocab=V) : 

    W_out = np.random.randn(h,vocab) * 0.02 
    b_out  = np.zeros((1,vocab))

    return W_out, b_out 


def output_forward(X, W_out, b_out) : # X is of shape (B,T,H) W is of shape (H,V) the result is of shape (B,T,V)

    logits = X @ W_out + b_out 
    probas = softmax(logits)

    cache = (X,probas) 
    return probas, cache 