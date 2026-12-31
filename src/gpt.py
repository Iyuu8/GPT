import numpy as np 
from transformer_block import TransformerBlock 
from output_layer import init_output_weights, output_forward 
from attention import init_weights_attention, attention_forward, H, N_HEADS
from layer_norm import init_layer_norm_weights, layer_norm
from feed_forward import init_weights_fnn, fnn, N
from embeddings import D, init_emdding, transform_embedding, V 
from positional_encoding import init_positional_encoding, pos_encode
from dataset import T


class GPT : 
    def __init__(self, t=T,n=N, h=H, n_heads = N_HEADS, dim=D, n_tranformer_blocks=1, vocab = V):
        self.embeddings = init_emdding(vocab,dim) 
        self.pos_mat = init_positional_encoding(t,dim)

        self.transformer_blocks = [TransformerBlock(n,h,n_heads,dim) for _ in range(n_tranformer_blocks)]

        # for the final layer's output 
        self.gamma, self.beta = init_layer_norm_weights(h)
        self.W_out, self.b_out = init_output_weights(h,vocab)

    def gpt_forward(self,batch) : # the batch is of shape (B,T)

        # embedding and positional encoding 
        X = pos_encode(batch,self.pos_mat,self.embeddings) # shape (B,T,H)

        # the pass trhough transformer blocks 
        blocks_caches = [] 
        for transformer_block in self.transformer_blocks : 
            X, cache = transformer_block.block_forward(X) 
            blocks_caches.append(cache)

        # output layer norm 
        X, cache_norm = layer_norm(X,self.gamma,self.beta) 

        #output layer 
        Y, cache_output = output_forward(X,self.W_out,self.b_out)

        return Y, cache_output, cache_norm, blocks_caches, batch


        
