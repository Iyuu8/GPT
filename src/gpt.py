import numpy as np 
from src.transformer_block import TransformerBlock
from src.output_layer import init_output_weights, output_forward, output_backward
from src.attention import init_weights_attention, attention_forward, H, N_HEADS
from src.layer_norm import init_layer_norm_weights, layer_norm, layer_norm_backward
from src.feed_forward import init_weights_fnn, fnn, N
from src.embeddings import D, init_emdding, transform_embedding, V 
from src.positional_encoding import init_positional_encoding, pos_encode, pos_encode_backward
from src.dataset import T
from src.optimizer import Adam
from src.utils import cross_entropy_loss
import random 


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

    def gpt_backward(self,cache_output, cache_norm, blocks_caches, batch,targets) : 
        # back prop through the output layer 
        dX_output_layer,dW_output_layer,db_output_layer = output_backward(self.W_out,cache_output,targets)

        #back prop through the final norm layer 
        dX_final_norm, dgamma, dbeta = layer_norm_backward(dX_output_layer, cache_norm)

        # back prop through the transformer blocks 
        dX_out_transformer_block = dX_final_norm
        grads_tranformer_blocks = []

        for transformerBlock, cache_transformer in zip(reversed(self.transformer_blocks), reversed(blocks_caches)):
            dX, grads = transformerBlock.block_backward(dX_out_transformer_block, cache_transformer)
            grads_tranformer_blocks.append(grads) 
            dX_out_transformer_block = dX 

        # back prop through the positional encoding and embedding layers 
        dX_out_pos_encode = dX_out_transformer_block # when we reach the final tranformer block, the gradient dX is no longer that of the output of a transformer block but of the layer before which is positional encoding
        dpos_mat, dembeddings = pos_encode_backward(dX_out_pos_encode, batch, self.pos_mat, self.embeddings)

        grads = {
            "dW_output_layer" : dW_output_layer,
            "db_output_layer" : db_output_layer, 
            "dgamma" : dgamma, 
            "dbeta" : dbeta,
            "grads_tranformer_blocks": grads_tranformer_blocks, 
            "dpos_mat" : dpos_mat,
            "dembeddings":dembeddings
        }

        

        return grads 

    def _grads_dict_list(self,grads) : 
        grads_list = [
            grads["dW_output_layer"],grads["db_output_layer"],
            grads["dgamma"],grads["dbeta"],
        ] 

        grads_tranformer_blocks = grads["grads_tranformer_blocks"]
        for grad_transformer in grads_tranformer_blocks : 
            # [self.W_q, self.W_k, self.W_v, self.W_o, self.W2, self.b2, self.gamma2, self.beta2, self.W1,self.b1, self.gamma1, self.beta1]
            """
            grads = {
                "W_q": dW_q, "W_k": dW_k, "W_v": dW_v, "W_o": dW_o,
                "W1": dW1, "b1": db1, "W2": dW2, "b2": db2,
                "gamma1": dgamma1, "beta1": dbeta1,
                "gamma2": dgamma2, "beta2": dbeta2,
            }
            """
            grads_list.extend([
                grad_transformer["W_q"],grad_transformer["W_k"],grad_transformer["W_v"],grad_transformer["W_o"],
                grad_transformer["W2"],grad_transformer["b2"],
                grad_transformer["gamma2"],grad_transformer["beta2"],
                grad_transformer["W1"],grad_transformer["b1"],
                grad_transformer["gamma1"],grad_transformer["beta1"]
            ])

        grads_list.extend([grads["dpos_mat"],grads["dembeddings"]])

        return grads_list
        

    def train(self, data_train, nb_epochs, print_epoch=5, lr=3e-4,betas=(0.9,0.999), data_val = None) : 
        # the train data is an array of tuples, each tuple contains an input batch and a target batch 

        optim = Adam(self.params(),lr,betas)
        loss_record = []
        
        for epoch in range(nb_epochs) : 

            loss_epoch = 0 
            random.shuffle(data_train)
            
            for batch_ind, train_batch in enumerate(data_train) : 
                X_batch, target_batch = train_batch

                target_hat , cache_output, cache_norm, blocks_caches, batch = self.gpt_forward(X_batch)
                loss_epoch += cross_entropy_loss(target_hat,target_batch) 
                grads = self.gpt_backward(cache_output, cache_norm, blocks_caches, batch, target_batch)
                grads_list = self._grads_dict_list(grads)

                
                optim.step(grads_list)

                if batch_ind % 5 == 0 : print("\nepoch %d, batch %d" %(epoch,batch_ind))

            loss_epoch /= len(data_train) 
            if epoch % print_epoch == 0: print("\nepoch %d, loss %.4f" % (epoch, loss_epoch))
            if data_val is not None:
                print("validation loss %.4f" % self.evaluate(data_val))
            self.save()
            loss_record.append(loss_epoch)

            self._set_params_post_train(optim.params)

        return optim.params, loss_record

    def evaluate(self, data):
        losses = []
        for x, y in data:
            probs = self.gpt_forward(x)[0]
            losses.append(cross_entropy_loss(probs, y))
        return np.mean(losses)

    def save(self, path="./model/model.npz"):
        np.savez(path, *self.params())

    def load(self, path="./model/model.npz"):
        with np.load(path) as d:
            for i, p in enumerate(self.params()):
                p[...] = d[f"arr_{i}"]      # fill the existing arrays in place




    def params(self) : 
        params = [self.W_out,self.b_out,self.gamma,self.beta]
        for transformerBlock in reversed(self.transformer_blocks) : 
            params.extend(transformerBlock.params())

        params.extend([self.pos_mat,self.embeddings])

        return params

    def _set_params_post_train(self, params):
        current_params = self.params()
        if len(params) != len(current_params):
            raise ValueError(
                f"Expected {len(current_params)} parameters, received {len(params)}"
            )
        for index, (current, updated) in enumerate(zip(current_params, params)):
            if current.shape != updated.shape:
                raise ValueError(
                    f"Parameter {index} has shape {updated.shape}; "
                    f"expected {current.shape}"
                )

        index = 0
        self.W_out, self.b_out, self.gamma, self.beta = params[index:index + 4]
        index += 4

        for transformer_block in reversed(self.transformer_blocks):
            (
                transformer_block.W_q,
                transformer_block.W_k,
                transformer_block.W_v,
                transformer_block.W_o,
                transformer_block.W2,
                transformer_block.b2,
                transformer_block.gamma2,
                transformer_block.beta2,
                transformer_block.W1,
                transformer_block.b1,
                transformer_block.gamma1,
                transformer_block.beta1,
            ) = params[index:index + 12]
            index += 12

        self.pos_mat, self.embeddings = params[index:index + 2]


        

