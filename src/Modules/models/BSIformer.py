import torch.nn as nn
import os
import sys
from src.Modules.models.BSIattention import AttentionBlock
import torch
import math
import numpy as np
import geotorch






class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 10000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])  # Exclude the last term to match the shape
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        """
        Args:
            x: `embeddings`, shape (batch, max_len, d_model)
        Returns:
            `encoder input`, shape (batch, max_len, d_model)
        """
        # print(x.shape,self.pe[:, : x.size(1)].shape)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)
    

class BSIformer(nn.Module):
    def __init__(
        self,num_t_pints = 1024, embed_dim = 32, hidden_dim = 128, num_layers = 2, num_classes = 4,
    ):
        """Vision Transformer.

        Args:
            embed_dim: Dimensionality of the input feature vectors to the Transformer
            hidden_dim: Dimensionality of the hidden layer in the feed-forward networks
                         within the Transformer
            num_channels: Number of channels of the input (3 for RGB)
            num_heads: Number of heads to use in the Multi-Head Attention block
            num_layers: Number of layers to use in the Transformer
            num_classes: Number of classes to predict
            patch_size: Number of pixels that the patches have per dimension
            num_patches: Maximum number of patches an image can have
            dropout: Amount of dropout to apply in the feed-forward network and
                      on the input encoding
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_t_pints = num_t_pints
        self.num_heads = 2
        self.num_layers = num_layers
        # num_classes = args.n_classes
        self.num_patches = 1
        self.dropout = 0.5
        n_channels = 22
        self.input_dim = num_t_pints
        self.latent_dim = 32
        self.num_classes = num_classes
        self.input_layer = nn.Linear(self.num_t_pints, self.embed_dim, bias=False)

        self.transformer = nn.Sequential(
            *(AttentionBlock( self.embed_dim, self.num_patches, self.hidden_dim, self.num_heads, dropout=self.dropout) for _ in range(self.num_layers))
        )
        
        self.dropout = nn.Dropout(self.dropout)
        self.positional_encoding = PositionalEncoding(self.embed_dim)
        self.student_proj = nn.Linear(self.embed_dim, 256, bias=False)
        geotorch.orthogonal(self.student_proj, "weight")

        self.mlp_head = nn.Linear(self.embed_dim, self.num_classes)

        # parameter information
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\nModel Architecture:")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}\n")

    def forward(self, x, train = False):
        # print(self.forward_feature(x))
        # print(x.shape)
        feature = self.forward_feature(x, train)
        logit = self.mlp_head(feature)
        # print(logit)
        # input()
            
        return logit, feature


    def forward_feature(self, x, train =False):
        x = self.input_layer(x)
        # print(x)
        x = self.positional_encoding(x)
        x = self.transformer(x)
        # print(x)

        x = x.mean(dim=1)

        # print(x.shape)
        # x = x.reshape(x.shape[0],-1)
        # print(x.shape)

        # x = x.reshape(x.shape[0],-1)

        return x 