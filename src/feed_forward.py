import numpy as np 
from src.attention import H
from src.utils import relu 

N = 512

def init_weights_fnn(h=H, n=N) :

    W1,W2 = np.random.randn(h,n) *0.02, np.random.randn(n,h) *0.02
    b1, b2 =  np.zeros((1,n)), np.zeros((1,h))

    return W1,b1, W2,b2



def fnn(X,weights) : # X of shape (B,T,H) (or (B,T,D) because H is the same as D here ) and W of shape

    W1,b1, W2,b2 = weights 
    Z = X @ W1 + b1
    A  = relu(Z)
    out = A @ W2 + b2

    cache = (X,Z,A)

    return out, cache 

def fnn_backward(dX_norm_final, cache, W1, W2) : # we need dX, dW1, db1, dW2, db2 


    X_fnn, Z, A = cache # (B,T,H), (B,T,N) * 2 

    b,t,h = X_fnn.shape 
    n = A.shape[-1]

    X_fnn_flat = X_fnn.reshape(-1,h) # shape (B*T,D)
    dX_norm_final_flat = dX_norm_final.reshape(-1,h) # shape (B*T,D)
    Z_flat, A_flat = Z.reshape(-1,n), A.reshape(-1,n) # shape (B*T,N)

    dW2 = A_flat.T @ dX_norm_final_flat # shape (N,D) 
    db2 = dX_norm_final_flat.sum(axis=0,keepdims=True).reshape(1,h) # shape (1,D) 

    dA = dX_norm_final_flat @ W2.T # shape (B*T,N)
    dZ = dA * np.where(Z_flat>0, 1,0) # (B*T,N)

    dW1 = X_fnn_flat.T @ dZ 
    db1 = dZ.sum(axis=0,keepdims=True).reshape(1,n) # shape (1,N)
    dX = dZ @ W1.T # shape (B*T,D)

    dX = dX.reshape(b,t,h)

    return dX, dW1, db1, dW2, db2


