import numpy as np
def softmax(X) : 
    X = X - X.max(axis=-1,keepdims = True)
    e = np.exp(X)
    return e / e.sum(axis=-1,keepdims = True)

def cross_entropy_loss(output,target_batch, eps=1e-12) : # output of the forward pass the shape is (B,T,V) the shape of the target batch is (B,T)

    V = output.shape[-1]

    flat_target = target_batch.flatten() # shape (B*T,)
    score_per_token_and_example = output.reshape(-1,V) # shape
    rows = np.arange(len(flat_target)) # literally an array with the indices of rows [0,1...,B*T-1]

    y_correct = score_per_token_and_example[rows,flat_target] # shape (B*T,) a single number per row 

    return - np.log(y_correct + eps).mean() # a scalar 

def relu(X) : 
    return np.where(X>0, X,0) 