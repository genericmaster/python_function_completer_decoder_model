
import os
import  sentencepiece as spm
import torch as pt
import math
device = pt.device('cuda')
import wandb


class InputEmbedding(pt.nn.Module):
    def __init__(self,vocab_size,embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedded_batch = None
        self.dict_embedding = pt.nn.Embedding(num_embeddings=vocab_size,embedding_dim=embedding_dim).to(device)
        pt.nn.init.kaiming_uniform_(self.dict_embedding.weight)
        self.input_embedding =None
        
    def embedding(self,batch_matrix):
        
        embeddings= self.dict_embedding
        self.embedded_batch = embeddings(batch_matrix)    
        return self.embedded_batch
    def positional_encoding(self,batch_embedding):
        postional_matrix = pt.zeros_like(batch_embedding).to(device)
        intermediate_calc = batch_embedding.shape[1]
        position_sin = pt.arange(intermediate_calc).unsqueeze(1).to(device)
        positions_cos = pt.arange(intermediate_calc).unsqueeze(1).to(device)
        intermediate_calc2= self.embedding_dim//2
        sin_embedding_dim = pt.arange(intermediate_calc2).to(device)
        cos_embedding_dim = pt.arange(intermediate_calc2).to(device)
        
        postional_matrix[:,:,0:intermediate_calc2]= pt.sin(position_sin/10000**((2*sin_embedding_dim)/self.embedding_dim)).to(device)
        postional_matrix[:,:,intermediate_calc2:]= pt.cos(positions_cos/10000**((2*cos_embedding_dim)/self.embedding_dim)).to(device)
        
        self.input_embedding = batch_embedding+(postional_matrix/pt.sqrt(pt.tensor(self.embedding_dim)))
        
        return self.input_embedding


class MaskedMultiHeadAttention(pt.nn.Module):
    def __init__(self, heads, embedding_dim):
        super().__init__()
        self.heads = heads
        self.embedding = embedding_dim
        self.head_dim = self.embedding // self.heads
        self.query = pt.nn.Linear(in_features=embedding_dim, out_features=embedding_dim)
        self.key = pt.nn.Linear(in_features=embedding_dim, out_features=embedding_dim)
        self.value = pt.nn.Linear(in_features=embedding_dim, out_features=embedding_dim)
        self.projection = pt.nn.Linear(in_features=embedding_dim, out_features=embedding_dim)

    def forward(self, input):
        sequence_length = input.shape[1]
        batch_size = input.shape[0]
        query = self.query(input)
        self.q = pt.reshape(query, shape=(batch_size, sequence_length, self.heads, self.head_dim)).permute(0, 2, 1, 3)
        key = self.key(input)
        self.k = pt.reshape(key, shape=(batch_size, sequence_length, self.heads, self.head_dim)).permute(0, 2, 1, 3)
        value = self.value(input)
        self.v = pt.reshape(value, shape=(batch_size, sequence_length, self.heads, self.head_dim)).permute(0, 2, 1, 3)
        context_vector = pt.nn.functional.scaled_dot_product_attention(query=self.q,key=self.k,value=self.v,is_causal=True)
        context_vector = context_vector.permute(0, 2, 1, 3).contiguous().reshape(batch_size, sequence_length, self.embedding) # removes the head dimension
        output = self.projection(context_vector)
        return output



class LayerNorm(pt.nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.gamma = pt.nn.Parameter(pt.ones(embedding_dim))
        self.beta = pt.nn.Parameter(pt.zeros(embedding_dim))

    def forward(self, input):
        mean = input.mean(dim=-1, keepdim=True)
        std = input.std(dim=-1, keepdim=True)
        normalization = (input - mean) / (std + 1e-08)
        normalized_embedding = (normalization * self.gamma) + self.beta
        return normalized_embedding



class FeedFoward(pt.nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.layer1 = pt.nn.Linear(in_features=embedding_dim, out_features=4 * embedding_dim)
        self.layer2 = pt.nn.Linear(in_features=4 * embedding_dim, out_features=embedding_dim)

    def forward(self, input):
        first_layer = self.layer1(input)
        activation = pt.relu(first_layer)
        second_layer = self.layer2(activation)
        return second_layer
    
    

#main purpose is to be an insatiation of a layer within the network
class DecoderBlock(pt.nn.Module):
    def __init__(self,heads,embedding_dim):
        super().__init__()
        self.self_attention = MaskedMultiHeadAttention(heads=heads,embedding_dim=embedding_dim)
        self.layer_norm_1 = LayerNorm(embedding_dim=embedding_dim)
        self.layer_norm_2 = LayerNorm(embedding_dim=embedding_dim)
        self.feed_foward = FeedFoward(embedding_dim=embedding_dim)
        
    def forward(self,x):
         # Pre-LN attention
        norm1 = self.layer_norm_1(x)
        attention_output = self.self_attention(norm1)
        residual = attention_output + x
        # Pre-LN feedforward
        norm2 = self.layer_norm_2(residual)
        mlp_output = self.feed_foward(norm2)
        output = residual + mlp_output
        return output
        
class Decoder(pt.nn.Module):
    def __init__(self,heads,blocks,embedding_dim):
        super().__init__()
        self.decoder_blocks_list = pt.nn.ModuleList([ DecoderBlock(embedding_dim=embedding_dim, heads=heads) for _ in range(blocks)])
        
    def forward(self,x):
        current = x
        for  decoder in self.decoder_blocks_list:
            current = decoder.forward(current)
        return current
        
        
        

class CodingModel(pt.nn.Module):
    def __init__(self, vocab_size, embedding_dim, heads, blocks):
        super().__init__()
        self.input_embedding = InputEmbedding(vocab_size=vocab_size, embedding_dim=embedding_dim)
        self.decoder_blocks = Decoder(heads=heads, blocks=blocks, embedding_dim=embedding_dim)
        self.loss = pt.nn.CrossEntropyLoss(reduction='mean', ignore_index=0)

    def forward(self, x):
        embeddings = self.input_embedding.embedding(x)
        positional_embed = self.input_embedding.positional_encoding(embeddings)
        decoder_context_matrix = self.decoder_blocks.forward(positional_embed)
        logits =decoder_context_matrix @ self.input_embedding.dict_embedding.weight.T
        return logits

    