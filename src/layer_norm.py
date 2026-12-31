import numpy as np 
from attention import H 

def init_layer_norm_weights(h=H) : 
    gamma, beta = np.ones((1,h)), np.zeros((1,h))

    return gamma, beta 

def layer_norm(X, gamma, beta, eps=1e-15 ) : 

    mean = X.mean(axis=-1,keepdims=True) # we take the mean along each row, shape (B,T,1)
    var = X.var(axis=-1,keepdims=True) # same for variance 
    std = np.sqrt(var + eps) 

    standarized = (X - mean) / std 
    
    cache = (standarized, std, gamma)
    
    return gamma * standarized + beta, cache

