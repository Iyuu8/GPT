import numpy as np 

from attention import init_weights_attention, attention_forward, H, N_HEADS
from layer_norm import init_layer_norm_weights, layer_norm
from feed_forward import init_weights_fnn, fnn, N
from embeddings import D 

# W_q,W_k,W_v,W_o
class TransformerBlock : 
    def __init__(self, n=N, h=H, n_heads = N_HEADS, dim=D):
        self.W_q, self.W_k, self.W_v, self.W_o = init_weights_attention(dim,h)

        self.W1,self.b1, self.W2, self.b2 = init_weights_fnn(h,n)
        
        self.gamma1, self.beta1 = init_layer_norm_weights(h)
        self.gamma1, self.beta1 = init_layer_norm_weights(h)

        self.n_heads = n_heads
        self.n = n
        self.dim = dim 
        self.h = h   

    def block_forward(self,X) : 
        X_norm_1, cache_norm_1 = layer_norm(X,self.gamma1,self.beta1)
        X1, cache_attention = attention_forward(X_norm_1,self.W_q,self.W_k,self.W_v,self.W_o,self.n_heads)
        X1 = X + X1 

        X_norm_2, cache_norm_2 = layer_norm(X1,self.gamma1,self.beta1)
        X2, cache_fnn = fnn(X_norm_2,(self.W1,self.b1,self.W2,self.b2))
        X2 = X1 + X2 

        cache = (cache_norm_1, cache_norm_2, cache_attention, cache_fnn)
        return X2, cache

        