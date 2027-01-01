import numpy as np 
from src.embeddings import D, V
from src.dataset import B, T
from src.utils import softmax

H = 128
N_HEADS = 4 

# what is bellow is the code for single head self attention 



def init_weights_attention_single(dim=D,h=H) : 
    W_q = np.random.randn(dim,h) * 0.02 
    W_k = np.random.randn(dim,h) * 0.02 
    W_v = np.random.randn(dim,h) * 0.02 

    return W_q, W_k, W_v 

def attention_forward_single(X, W_q,W_k,W_v) : 

    Q, K, V = X @ W_q, X @ W_k, X @ W_v # of shape (B,T,H)
    h = K.shape[2]
    scores = Q @ K.swapaxes(1,2) / np.sqrt(h) # multiply shape (B,T,H) with (B,H,T) to get shape (B,T,T) the scores here are the logits measuring the compatibility of each token with the other words of the input  

    t = scores.shape[1] # the scores are of shape (B,T,T) 
    causal_mask = np.triu(np.ones((t,t),dtype=bool),k=1)
    scores = np.where(causal_mask,-np.inf,scores) 

    weights = softmax(scores) 
    out = weights @ V # output of shape (B,T,H)

    cache = (X, Q, K, V, weights) # needed for training 

    return out, cache 


# this is the code for multihead self attention 

def init_weights_attention(dim=D, h=H) : 
    W_q,W_k,W_v,W_o = (np.random.randn(dim,h) * 0.02 for _ in range(4)) 
    return W_q,W_k,W_v,W_o

def _split_heads(M,n_heads = N_HEADS) : # M here is of shape (B,T,H) it is the result of matmul of input of shape (B,T,D) with one of the weight matrices of shape (D,H)
    b,t,h = M.shape

    return M.reshape(b,t,n_heads,h//n_heads).swapaxes(1,2) # the result we get is of shape (B,N_HEADS,T,H/N_HEADS) it is literally the same as single head attention but this time one matrix of shape (T,H) ( actually H/4 here) for each batch and each head 

def _merge_heads(M) : # the reverse process of earlier to get a matrix of shape (B,T,H)

    b, n_heads, t, h_div_head = M.shape 

    return M.swapaxes(1,2).reshape(b,t,n_heads * h_div_head)


def attention_forward(X,W_q,W_k,W_v,W_o, n_heads = N_HEADS) : 

    Q,K,V = (_split_heads(X @ W,n_heads) for W in [W_q,W_k,W_v] ) # of shape (B,n_heads,T,H/n_heads)

    h_div_heads = K.shape[3]
    t = K.shape[2]

    scores = Q @ K.swapaxes(2,3) / np.sqrt(h_div_heads) # shape (B,n_heads,T,T)
    causal_mask = np.triu(np.ones((t,t),dtype=bool),k=1)
    scores = np.where(causal_mask, -np.inf, scores)

    weights = softmax(scores)

    concat = _merge_heads(weights @ V ) # (B,n_heads,T,T) * (B,n_heads,T,H/n_heads) -> (B,n_heads,T,H/n_heads) -> (B,T,H) ( here H = D )

    out = concat @ W_o # (B,T,H) * (D,H) -> (B,T,H)

    cache = (X, Q, K, V, weights, concat) 

    return out, cache 

def attention_backward(dout, cache, W_q, W_k, W_v, W_o):
    X, Q, K, V, weights, concat = cache
    D = X.shape[-1]
    n_heads, d = Q.shape[1], Q.shape[-1]

    def flat(M):
        return M.reshape(-1, D)

    # output projection
    dW_o = flat(concat).T @ flat(dout)
    dO = _split_heads(dout @ W_o.T, n_heads)          # shape (B, h, T, d)

    # weights @ V
    dweights = dO @ V.swapaxes(-2, -1)                # shape (B, h, T, T)
    dV = weights.swapaxes(-2, -1) @ dO                # shape (B, h, T, d)

    # softmax
    dS = weights * (dweights - (weights * dweights).sum(axis=-1, keepdims=True))

    # scores = Q @ K^T / sqrt(d)
    dQ = dS @ K / np.sqrt(d)
    dK = dS.swapaxes(-2, -1) @ Q / np.sqrt(d)

    dQ, dK, dV = _merge_heads(dQ), _merge_heads(dK), _merge_heads(dV)

    # input projections
    dW_q = flat(X).T @ flat(dQ)
    dW_k = flat(X).T @ flat(dK)
    dW_v = flat(X).T @ flat(dV)

    dX = dQ @ W_q.T + dK @ W_k.T + dV @ W_v.T         # (B, T, D)

    return dX, dW_q, dW_k, dW_v, dW_o