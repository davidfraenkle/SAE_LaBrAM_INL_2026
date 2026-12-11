import torch
from torch import nn
import torch.nn.functional as F
import math

class AnthropicTopK_SAE(nn.Module):
    """
    Anthropic-style Sparse Autoencoder (Top-k)
    Correction des conflits d'initialisation et du flux de gradients.
    """
    def __init__(self, d_in, d_hidden, k, scale_factor=1.0, noise_scale=0.1, initial_data = None, verbose=True):
        super().__init__()
        self.d_in = d_in           # Ex: 86200 (Sortie LaBraM)
        self.d_hidden = d_hidden   # Ex: 4096 (Espace latent)
        self.k = k                 # Ex: 32 (Nombre de neurones actifs)
        self.noise_scale = noise_scale
        self.register_buffer('scale_factor', torch.tensor(float(scale_factor)))

        if verbose: print(f"d_in: {self.d_in}, d_hidden: {self.d_hidden},k: {self.k}")
        
        self.encoder = nn.Linear(self.d_in, self.d_hidden, bias=False)
        
        # Décodeur (Poids séparés ou liés, on les sépare ici pour plus de flexibilité, 
        # mais on les initialise avec la transposée)
        self.decoder = nn.Linear(self.d_hidden, self.d_in, bias=False)

        if initial_data is not None:
            if verbose: print("Initializing weights with real data samples...")
            # initial_data shape should be [d_hidden, d_in] (e.g., 3200, 800)
            self.decoder.weight.data = initial_data.t().clone()
        else:
            # Fallback to random if no data provided
            nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5))
        
        # Normalisation des poids du décodeur (Très important pour Top-K)
        self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)
        self.encoder.weight.data = self.decoder.weight.data.t().clone()

        # Biais de pré-encodage (b_pre) / décodage
        self.b_pre = nn.Parameter(torch.zeros(self.d_in))

        self.b_enc = nn.Parameter(torch.zeros(self.d_hidden))

    def encode(self, x):
        x = x * self.scale_factor

        x_centered = x - self.b_pre.to(x.device)
        z_pre = self.encoder(x_centered) + self.b_enc.to(x.device)

        if self.k < z_pre.size(1):
            if self.training and self.noise_scale > 0:
                noise = torch.randn_like(z_pre) * self.noise_scale
                z_for_topk = z_pre + noise
            else:
                z_for_topk = z_pre

            topk_vals, topk_idx = torch.topk(z_for_topk, self.k, dim=1)
            
            z_sparse = torch.zeros_like(z_pre)
            actual_vals = z_pre.gather(1, topk_idx)
            z_sparse.scatter_(1, topk_idx, actual_vals)
        else:
            z_sparse = z_pre

        # THE FIX: Apply ReLU to the sparse tensor, not the dense one
        return F.relu(z_sparse)


    def forward(self, x):
        """
        x shape: [Batch, d_in] (Les embeddings de LaBraM)
        """
        # Encodage Sparse
        z_sparse = self.encode(x)
        
        # Décodage (Reconstruction)
        x_hat_scaled = self.decoder(z_sparse) + self.b_pre

        x_hat = x_hat_scaled / self.scale_factor
        
        return x_hat, z_sparse
    
    def decode(self, z):
        """
        Transforme les activations latentes (3200) en reconstruction (800)
        """
        return self.decoder(z) + self.b_pre
    
    def load_state_dict(self, state_dict, strict=True):
        if 'b_pre' not in state_dict:
            print("b_pre missing, setting to zero.")
            state_dict['b_pre'] = self.b_pre.data.clone()
            
        if 'b_enc' not in state_dict:
            print("b_enc missing, setting to zero.")
            state_dict['b_enc'] = self.b_enc.data.clone()

        if 'scale_factor' not in state_dict:
            print("scale_factor missing, setting to 1.0.")
            state_dict['scale_factor'] = torch.tensor(1.0)

        return super().load_state_dict(state_dict, strict=strict)

import torch
import torch.nn as nn
import torch.nn.functional as F

class HardRoutedPartition_SAE(nn.Module):
    """
    Anthropic-style Sparse Autoencoder with Hard Routed Latent Partitioning.
    Forces strict Top-K quotas into a Subject Subspace and a Universal Subspace
    to prevent dimensional collapse during overlap penalty training.
    """
    def __init__(self, d_in, d_hidden, k_sub, k_univ, num_subject_dims, scale_factor=1.0, noise_scale=0.1, initial_data=None, verbose=True):
        super().__init__()
        self.d_in = d_in                       
        self.d_hidden = d_hidden               
        self.k_sub = k_sub                     
        self.k_univ = k_univ                   
        self.num_subject_dims = num_subject_dims 
        self.noise_scale = noise_scale
        self.register_buffer('scale_factor', torch.tensor(float(scale_factor)))

        if verbose: 
            print(f"--- Hard-Routed SAE Initialized ---")
            print(f"Dimensions: {self.d_in} -> {self.d_hidden}")
            print(f"Subject Subspace: Dims 0 to {self.num_subject_dims-1} | Quota: Top-{self.k_sub}")
            print(f"Universal Subspace: Dims {self.num_subject_dims} to {self.d_hidden-1} | Quota: Top-{self.k_univ}")
        
        # Encoder
        self.encoder = nn.Linear(self.d_in, self.d_hidden, bias=False)
        
        # Decoder (Tied transposed weights, normalized per Top-K standards)
        self.decoder = nn.Linear(self.d_hidden, self.d_in, bias=False)

        if initial_data is not None:
            if verbose: print("Initializing weights with real data samples...")
            # initial_data shape should be [d_hidden, d_in] (e.g., 3200, 800)
            self.decoder.weight.data = initial_data.t().clone()
        else:
            # Fallback to random if no data provided
            nn.init.kaiming_uniform_(self.decoder.weight, a=math.sqrt(5))

        self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)
        self.encoder.weight.data = self.decoder.weight.data.t().clone()
        
        # Pre-encoder and latent biases
        self.b_pre = nn.Parameter(torch.zeros(self.d_in))
        self.b_enc = nn.Parameter(torch.zeros(self.d_hidden))

        # Register binary mask for the loss calculation 
        mask = torch.zeros(self.d_hidden)
        mask[:self.num_subject_dims] = 1.0
        self.register_buffer('subject_mask', mask)

    def encode(self, x):
        x = x * self.scale_factor
        x_centered = x - self.b_pre.to(x.device)
        
        # Calculate full pre-activations
        z_pre = self.encoder(x_centered) + self.b_enc.to(x.device)

        # Inject noise during training (Anthropic standard)
        if self.training and self.noise_scale > 0:
            noise = torch.randn_like(z_pre) * self.noise_scale
            z_for_topk = z_pre + noise
        else:
            z_for_topk = z_pre

        # ---------------------------------------------------------
        # THE FIX: Use Ellipsis (...) and dim=-1 for shape-agnostic routing
        # ---------------------------------------------------------
        
        # Split for routing calculations (targets the last dimension)
        z_pre_sub = z_for_topk[..., :self.num_subject_dims]
        z_pre_univ = z_for_topk[..., self.num_subject_dims:]
        
        # Split original values for actual gathering
        z_actual_sub = z_pre[..., :self.num_subject_dims]
        z_actual_univ = z_pre[..., self.num_subject_dims:]

        # 1. Subject Routing Quota
        topk_vals_sub, topk_idx_sub = torch.topk(z_pre_sub, self.k_sub, dim=-1)
        z_sparse_sub = torch.zeros_like(z_pre_sub)
        actual_vals_sub = z_actual_sub.gather(-1, topk_idx_sub)
        z_sparse_sub.scatter_(-1, topk_idx_sub, actual_vals_sub)

        # 2. Universal Routing Quota
        topk_vals_univ, topk_idx_univ = torch.topk(z_pre_univ, self.k_univ, dim=-1)
        z_sparse_univ = torch.zeros_like(z_pre_univ)
        actual_vals_univ = z_actual_univ.gather(-1, topk_idx_univ)
        z_sparse_univ.scatter_(-1, topk_idx_univ, actual_vals_univ)

        # 3. Recombine the sparse vectors
        z_sparse = torch.cat([z_sparse_sub, z_sparse_univ], dim=-1)

        # Apply ReLU to the recombined sparse tensor
        return F.relu(z_sparse)

    def forward(self, x):
        z_sparse = self.encode(x)
        x_hat_scaled = self.decoder(z_sparse) + self.b_pre
        x_hat = x_hat_scaled / self.scale_factor
        return x_hat, z_sparse
    
    def decode(self, z):
        return self.decoder(z) + self.b_pre

# =====================================================================
# OVERLAP LOSS FUNCTION
# =====================================================================

def calculate_masked_overlap_loss(z_sparse, subject_labels, subject_mask, lambda_penalty=0.1):
    z_subject_only = z_sparse * subject_mask 
    
    similarity_matrix = torch.matmul(z_subject_only, z_subject_only.t())
    
    labels_row = subject_labels.unsqueeze(0)
    labels_col = subject_labels.unsqueeze(1)
    different_subject_mask = (labels_row != labels_col).float()
    
    penalized_overlaps = similarity_matrix * different_subject_mask
    
    num_valid_pairs = different_subject_mask.sum()
    
    overlap_loss = lambda_penalty * (penalized_overlaps.sum() / (num_valid_pairs + 1e-8))
    
    return overlap_loss
# =====================================================================
# EXAMPLE USAGE IN TRAINING LOOP
# =====================================================================
"""
# 1. Initialization
model = HardRoutedPartition_SAE(
    d_in=800, 
    d_hidden=3200, 
    k_sub=4,              # 4 neurons dedicated to identity
    k_univ=28,            # 28 neurons dedicated to data features
    num_subject_dims=400  # The address space for identity
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 2. Inside your training loop
for neural_data, subject_labels in dataloader:
    optimizer.zero_grad()
    
    x_hat, z_sparse = model(neural_data)
    
    # Calculate Mean Squared Error
    loss_mse = F.mse_loss(x_hat, neural_data)
    
    # Calculate Orthogonal Partition Penalty
    loss_overlap = calculate_masked_overlap_loss(
        z_sparse=z_sparse, 
        subject_labels=subject_labels, 
        subject_mask=model.subject_mask, 
        lambda_penalty=0.05
    )
    
    # Combine and backpropagate
    loss_total = loss_mse + loss_overlap
    loss_total.backward()
    optimizer.step()
"""
