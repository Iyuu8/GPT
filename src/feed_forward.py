import numpy as np 
from attention import H

N = 512

def init_weights_fnn(h=H, n=N) :

    W1,W2 = np.random.randn(h,n) *0.02, np.random.randn(n,h) *0.02
    b1, b2 =  np.zeros((1,n)), np.zeros((1,h))

    return W1,b1, W2,b2

def relu(X) : 
    return np.where(X>0, X,0) 

def fnn(X,weights) : # X of shape (B,T,H) (or (B,T,D) because H is the same as D here ) and W of shape

    W1,b1, W2,b2 = weights 
    Z = X @ W1 + b1
    A  = relu(Z)
    out = A @ W2 + b2

    cache = (X,Z,A)

    return out, cache 
