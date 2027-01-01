import numpy as np 
from src.attention import H 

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

def layer_norm_backward(dX_out, cache_norm) : # we need dgamma and dbeta from here 

    # dX_out of shape (B,T,H)
    h = dX_out.shape[-1]

    standarized, std, gamma = cache_norm  
    standarized_flat = standarized.reshape(-1,standarized.shape[-1]) # shape(B*T,H) 
    dX_out_flat = dX_out.reshape(-1,dX_out.shape[-1]) # shape(B*T,H) 

    dgamma = (dX_out_flat * standarized_flat).sum(axis=0,keepdims=True).reshape(1,h)  
    dbeta = dX_out_flat.sum(axis=0,keepdims=True).reshape(1,h)

    g = dX_out * gamma # shape(B,T,H) 

    dX = (g - g.mean(axis=-1,keepdims=True) - standarized * np.mean(standarized*g, axis=-1,keepdims=True))/std # mean(g) and mean(standarized*g) of shape (B,T,1)  

    return dX, dgamma, dbeta 
     

