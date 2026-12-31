import numpy as np 
from embeddings import D, V
from dataset import B, T

H = 128
N_HEADS = 4 

# what is bellow is the code for single head self attention 

def softmax(X) : 
    X = X - X.max(axis=-1,keepdims = True)
    e = np.exp(X)
    return e / e.sum(axis=-1,keepdims = True)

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

