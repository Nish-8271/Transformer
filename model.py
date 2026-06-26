import math

import torch
import torch.nn as nn

class InputEmbedding(nn.Module):

    def __init__(self,d_model:int,vocab_size:int):
        super().__init__()
        self.d_model=d_model
        self.vocab_size=vocab_size
        self.embedding=nn.Embedding(vocab_size,d_model)

    def forward(self,x):
        return self.embedding(x)*math.sqrt(self.d_model)
    

class PositionalEncoding(nn.Module):

    def __init__(self,d_model:int,seq_len:int,dropout:float)-> None:
        super().__init__()
        self.d_model=d_model
        self.seq_len=seq_len
        self.dropout=nn.Dropout(dropout)

        #Create a Matrix(seq_len,d_model)
        pe=torch.zeros(seq_len,d_model)

        #Create a vector of (seq_length,1)
        position=torch.arange(0,seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0,d_model,2).float()*(-math.log(1000.0)/d_model))

        #Apply the sin to even positions 
        pe[:,0::2]=torch.sin(position * div_term)

        #Apply the cos to odd positions 
        pe[:,1::2]=torch.cos(position * div_term)

        # Add batch dimension and expand: [batch_size, seq_len,d_model]
        pe=pe.unsqueeze(0) #(1,seq_len,d_model)

        self.register_buffer('pe',pe)

    def forward(self,x):
        x= x+ (self.pe[:,:x.shape[1],:]).requires_grad_(False) #requires_grad_(False)->Means it is not a learnable parameter
        return self.dropout(x)


## Layer Normalization

class LayerNormalization(nn.Module):

    def __init__(self,eps:float= 10**-6)-> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1)) #Multiplied
        self.bias= nn.Parameter(torch.zeros(1)) #Added

    def forward(self,x):
        mean=x.mean(-1,keepdim=True)
        std=x.std(-1,keepdim=True)
        return self.alpha*(x-mean)/(std+self.eps)+self.bias
    

## Feed Forward Block

class FeedForwardBlock(nn.Module):
    
    def __init__(self,d_model: int, d_ff: int, dropout: float)-> None:
        super().__init__()
        self.linear_1= nn.Linear(d_model,d_ff) # W1 and b1
        self.dropout= nn.Dropout(dropout)
        self.linear_2= nn.Linear(d_ff,d_model) # W2 and b2

    def forward(self,x):
        #(Batch ,seq_len,d_model) --> (Batch , Seq_len ,d_ff) --> (Batch,seq_len,d_model)
         return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))