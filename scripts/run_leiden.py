import os
import torch
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from pathlib import Path
import datetime
import shutil

import leidenalg
import igraph as ig

from utils.config_parser import parse_dynamic_config
from src.data_processing.data_manager import ExperimentDataManager

# Assuming this is available in your environment from previous steps
from data_processing.ref.data_methods import get_max_activations

# =============================================================================
# CLUSTERING ALGORITHMS
# =============================================================================

def build_subject_activation_matrix(activations, s_labels, num_neurons, num_subjects, threshold=0.01):
    """
    Builds a sparse matrix of neuron activations per subject using direct tensors.
    """
    print("Building Neurons x Subjects activation matrix...")
    
    # Initialize a dense tensor to accumulate activations
    subject_activations = torch.zeros((num_subjects, num_neurons), dtype=torch.float32)
    subject_token_counts = torch.zeros(num_subjects, dtype=torch.float32)
    
    # Flatten temporal dimensions if processing sequences (e.g., [batch, seq, features])
    if activations.dim() > 2:
        seq_len = activations.shape[1]
        activations = activations.view(-1, num_neurons)
        s_labels = s_labels.repeat_interleave(seq_len)
    
    # Ensure data is on CPU for accumulation
    activations = activations.cpu()
    s_labels = s_labels.cpu().long()
    
    # Scatter add the activations into the corresponding subject rows
    subject_activations.index_add_(0, s_labels, activations)
    
    # Count the number of tokens processed per subject
    unique_ids, counts = torch.unique(s_labels, return_counts=True)
    subject_token_counts.index_add_(0, unique_ids, counts.float())
        
    # Prevent division by zero
    subject_token_counts[subject_token_counts == 0] = 1.0
    
    # Compute the mean activation per subject
    subject_activations /= subject_token_counts.unsqueeze(1)
    
    # Transpose to get the requested shape: [Neurons, Subjects]
    neuron_by_subject = subject_activations.T
    
    # Apply sparsity threshold
    neuron_by_subject[neuron_by_subject < threshold] = 0
    
    # Convert to scipy sparse matrix
    sparse_adj = sp.csr_matrix(neuron_by_subject.numpy())
    return sparse_adj

def run_leiden_clustering(sparse_adj_matrix, resolution_parameter=1.0):
    """
    Converts the sparse matrix to a graph and runs the Leiden algorithm.
    """
    print("Converting adjacency matrix to igraph...")
    
    sources, targets = sparse_adj_matrix.nonzero()
    weights = sparse_adj_matrix.data
    
    num_nodes = sparse_adj_matrix.shape[0]
    graph = ig.Graph(n=num_nodes, edges=list(zip(sources, targets)), directed=False)
    graph.es["weight"] = weights
    
    print(f"Graph built with {num_nodes} nodes and {len(weights)} edges.")
    print("Running Leiden algorithm (this may take a while)...")
    
    partition = leidenalg.find_partition(
        graph, 
        leidenalg.CPMVertexPartition, 
        weights=graph.es["weight"],
        resolution_parameter=resolution_parameter
    )
    
    feature_clusters = {}
    for cluster_id, nodes in enumerate(partition):
        for node in nodes:
            feature_clusters[node] = cluster_id
    
    num_clusters = len(partition)
    print(f"Leiden algorithm finished. Found {num_clusters} communities.")
    
    return feature_clusters, num_clusters

# =============================================================================
# EXPERIMENT PIPELINE
# =============================================================================

def run_global_leiden_pipeline(config, master_run_dir, subjects_list):
    """Core orchestrator for extracting activations, building adjacencies, and clustering."""
    layer = config['base_model']['layer_to_extract']
    k_sae = config['sae_architecture']['top_k_final']
    train_type = config['sae_architecture']['train_type']
    train_version = config['sae_architecture']['train_version']
    force_rerun = config['experiment']['force_rerun']
    
    threshold = config['clustering']['activation_threshold']
    adj_threshold = config['clustering']['adj_threshold']
    resolution = config['clustering']['resolution_parameter']
    
    num_subjects = len(subjects_list)
    
    # Define artifact paths inside the dynamic directory
    matrix_path = master_run_dir / 'global_neurons_x_subjects.pth'
    binary_matrix_path = master_run_dir / 'global_binary_n_s.npy'
    inverse_overlap_path = master_run_dir / 'global_inverse_overlap.npy'
    adj_matrix_path = master_run_dir / 'global_neuron_adjacency.npz'
    group_path = master_run_dir / 'global_groups.csv'
    metrics_path = master_run_dir / 'metrics.csv'

    # --- PASS 1: Build or Load the Global Matrix ---
    if not matrix_path.exists() or force_rerun:
        print("Fetching maximum activations from base models...")
        
        activations, dim_labels, s_labels = get_max_activations(
            subjects=list(subjects_list), 
            layer=layer, 
            k=k_sae, 
            train_type=train_type, 
            train_version=train_version
        )
        
        num_neurons = activations.shape[-1]
        
        # Map physical subject IDs robustly (converting strings to ints to prevent KeyError)
        unique_subjects = sorted(list(subjects_list))
        subj_to_idx = {int(subj): idx for idx, subj in enumerate(unique_subjects)}
        mapped_s_labels = torch.tensor([subj_to_idx[int(s.item())] for s in s_labels], dtype=torch.long)

        sparse_n_s = build_subject_activation_matrix(
            activations=activations, 
            s_labels=mapped_s_labels,
            num_neurons=num_neurons, 
            num_subjects=num_subjects, 
            threshold=threshold
        )
        torch.save(sparse_n_s, matrix_path)
        print(f"Saved global sparse matrix to {matrix_path}")
    else:
        print("Loading existing global matrix from disk...")
        sparse_n_s = torch.load(matrix_path, weights_only=False)

    # Convert to dense for mathematical overlap calculations
    dense_n_s = sparse_n_s.toarray() if hasattr(sparse_n_s, 'toarray') else sparse_n_s.numpy()
    
    # Binary map: 1 if neuron fired for the subject, 0 otherwise
    binary_n_s = (dense_n_s > threshold).astype(int)
    neuron_overlap = binary_n_s.sum(axis=1) 
    inverse_overlap_matrix = np.where(neuron_overlap > 0, 1.0 / neuron_overlap, 0.0)

    if not binary_matrix_path.exists() or force_rerun:
        np.save(binary_matrix_path, binary_n_s)
        np.save(inverse_overlap_path, inverse_overlap_matrix)

    # --- PASS 2: Global Leiden Clustering ---
    if not group_path.exists() or force_rerun:
        print("Computing Neuron x Neuron adjacency from subject profiles...")
        norm_n_s = normalize(dense_n_s, axis=1, norm='l2')
        neuron_adj_matrix = norm_n_s @ norm_n_s.T
        
        neuron_adj_matrix[neuron_adj_matrix < adj_threshold] = 0
        np.fill_diagonal(neuron_adj_matrix, 0)
        sparse_neuron_adj = sp.csr_matrix(neuron_adj_matrix)
        
        sp.save_npz(adj_matrix_path, sparse_neuron_adj)
        
        # Execute Leiden
        neuron_groups, num_clusters = run_leiden_clustering(sparse_neuron_adj, resolution_parameter=resolution)
        
        df_groups = pd.DataFrame({
            'neuron_id': np.arange(len(neuron_groups)),
            'cluster_id': [neuron_groups.get(i, -1) for i in range(len(neuron_groups))]
        })
        df_groups.to_csv(group_path, index=False)
    else:
        df_groups = pd.read_csv(group_path)
        num_clusters = df_groups['cluster_id'].nunique()

    # --- PASS 3: Compute Per-Subject Metrics ---
    print("Calculating final per-subject metrics...")
    metrics_list = []
    
    for subj_idx, subj_id in enumerate(subjects_list):
        subj_activations = dense_n_s[:, subj_idx]
        subj_binary = binary_n_s[:, subj_idx]
        active_neurons = subj_binary.sum()
        
        if active_neurons > 0:
            monosemantic_score = (subj_binary * inverse_overlap_matrix).sum() / active_neurons
        else:
            monosemantic_score = 0.0

        metrics_list.append({
            'subject_id': subj_id,
            'layer': layer,
            'k_sae': k_sae,
            'thresh': threshold,
            'global_clusters': num_clusters,
            'active_neurons': active_neurons,
            'mean_activation': subj_activations.mean(),
            'monosemantic_score': monosemantic_score,
            'matrix_path': str(matrix_path.name),
            'adj_matrix_path': str(adj_matrix_path.name),
            'group_path': str(group_path.name)
        })

    df_metrics = pd.DataFrame(metrics_list)
    df_metrics.to_csv(metrics_path, index=False)
    print(f"Pipeline complete. Target metrics saved to {metrics_path}")

# =============================================================================
# ORCHESTRATOR
# =============================================================================

def main():
    # 1. Dynamic Config Initialization
    config = parse_dynamic_config()
    layer = config['base_model']['layer_to_extract']
    k_sae = config['sae_architecture']['top_k_final']
    
    # 2. Inject parameters into the experiment name for clean routing
    orig_name = config['experiment']['name']
    config['experiment']['name'] = f"{orig_name}/layer{layer}_k{k_sae}"
    
    # 3. Data Manager Setup
    manager = ExperimentDataManager(config)
    raw_base, processed_base, master_run_dir = manager.setup_workspace()
    
    print(f"Master Export Directory: {master_run_dir}")

    # 4. Gatekeeper Verification & Discovery
    subjects = manager.discover_subjects(raw_base)
    if not subjects:
        raise ValueError("No subjects found. Please verify raw data folder contents or config lists.")
        
    manager.verify_and_prepare_data(raw_base, processed_base, subjects)

    # 5. Route Execution
    try:
        run_global_leiden_pipeline(config, master_run_dir, subjects)
        print("\nGlobal Leiden Clustering Completed Successfully.")
    except Exception as e:
        print(f"\nPipeline execution failed: {e}")

if __name__ == "__main__":
    main()