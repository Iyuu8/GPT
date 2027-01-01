import numpy as np 

from src.attention import init_weights_attention, attention_forward, H, N_HEADS, attention_backward
from src.layer_norm import init_layer_norm_weights, layer_norm, layer_norm_backward
from src.feed_forward import init_weights_fnn, fnn, N, fnn_backward
from src.embeddings import D 

# W_q,W_k,W_v,W_o
class TransformerBlock : 
    def __init__(self, n=N, h=H, n_heads = N_HEADS, dim=D):
        self.W_q, self.W_k, self.W_v, self.W_o = init_weights_attention(dim,h)

        self.W1,self.b1, self.W2, self.b2 = init_weights_fnn(h,n)
        
        self.gamma1, self.beta1 = init_layer_norm_weights(h)
        self.gamma2, self.beta2 = init_layer_norm_weights(h)

        self.n_heads = n_heads
        self.n = n
        self.dim = dim 
        self.h = h   

    def block_forward(self,X) : 
        X_norm_1, cache_norm_1 = layer_norm(X,self.gamma1,self.beta1)
        X1, cache_attention = attention_forward(X_norm_1,self.W_q,self.W_k,self.W_v,self.W_o,self.n_heads)
        X1 = X + X1

        X_norm_2, cache_norm_2 = layer_norm(X1,self.gamma2,self.beta2)
        X2, cache_fnn = fnn(X_norm_2,(self.W1,self.b1,self.W2,self.b2))
        X2 = X1 + X2 

        cache = (cache_norm_1, cache_norm_2, cache_attention, cache_fnn)
        return X2, cache

    def block_backward(self, dX2, cache):
        cache_norm_1, cache_norm_2, cache_attention, cache_fnn = cache

        # second half: FFN, then LN2
        d_ffn, dW1, db1, dW2, db2 = fnn_backward(dX2, cache_fnn, self.W1, self.W2)
        d_ln2, dgamma2, dbeta2 = layer_norm_backward(d_ffn, cache_norm_2)
        dX1 = dX2 + d_ln2

        # first half: attention, then LN1
        d_att, dW_q, dW_k, dW_v, dW_o = attention_backward(
            dX1, cache_attention, self.W_q, self.W_k, self.W_v, self.W_o)
        d_ln1, dgamma1, dbeta1 = layer_norm_backward(d_att, cache_norm_1)
        dX = dX1 + d_ln1

        grads = {
            "W_q": dW_q, "W_k": dW_k, "W_v": dW_v, "W_o": dW_o,
            "W1": dW1, "b1": db1, "W2": dW2, "b2": db2,
            "gamma1": dgamma1, "beta1": dbeta1,
            "gamma2": dgamma2, "beta2": dbeta2,
        }
        return dX, grads

    def params(self) : 
        return [self.W_q, self.W_k, self.W_v, self.W_o, self.W2, self.b2, self.gamma2, self.beta2, self.W1,self.b1, self.gamma1, self.beta1]