import numpy as np 

from src.attention import H
from src.embeddings import V
from src.utils import softmax 

def init_output_weights(h=H,vocab=V) : 

    W_out = np.random.randn(h,vocab) * 0.02 
    b_out  = np.zeros((1,vocab))

    return W_out, b_out 


def output_forward(X, W_out, b_out) : # X is of shape (B,T,H) W is of shape (H,V) the result is of shape (B,T,V)

    logits = X @ W_out + b_out 
    probas = softmax(logits)

    cache = (X,probas) 
    return probas, cache 

def output_backward(W_out,cache,targets) : # we want dW_out, dX, db_out from this operation

    X, probas = cache # (B,T,H) , (B,T,V) 
    b,t,v = probas.shape

    probas_flat = probas.reshape(-1,v).copy()
    targets_flat = targets.flatten() 
    rows = np.arange(len(targets_flat)) 

    probas_flat[rows,targets_flat] -=1
    dZ = probas_flat / (b * t) # (P - Y) / (B * T) the shape is (B*T, V) 

    X_flat = X.reshape(-1,X.shape[-1]) # shape (B*T,H)

    dW_out = X_flat.T @ dZ # (H,B*T) * (B*T,V) -> (H,V) 
    db_out = dZ.sum(axis=0).reshape(1,v) # shape (1,V) 
    dX = dZ @ W_out.T # (B*T,V) * (V,H) -> (B*T,H)

    dX = dX.reshape(b,t,dX.shape[-1])

    return dX,dW_out,db_out