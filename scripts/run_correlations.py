import os 
from pathlib import Path

# =============================================================================
# ULTIMATE HPC CONTAINER PATCH
# Redirects all libraries (pyhealth, pynwb, huggingface, wandb, matplotlib) 
# =============================================================================
_cache_dir = os.path.abspath("./.local_cache")
Path(_cache_dir).mkdir(parents=True, exist_ok=True)

os.environ["HOME"] = _cache_dir
os.environ["XDG_CACHE_HOME"] = _cache_dir
os.environ["XDG_CONFIG_HOME"] = _cache_dir
os.environ["WANDB_DIR"] = _cache_dir
os.environ["HF_HOME"] = _cache_dir

import yaml
import torch
import numpy as np
import pandas as pd
import tqdm
from pathlib import Path
import datetime

from src.utils.config_parser import parse_dynamic_config
from src.data_processing.data_manager import ExperimentDataManager
from src.utils.data import load_cross_data, get_subject_datasets
from src.data_processing.cross_loader import load_and_pool_cross_subjects

from src.models.labram_fine_tuned import LitEEGPTCausal
from src.models.sae import AnthropicTopK_SAE, HardRoutedPartition_SAE

# =============================================================================
# STATISTICAL CORE MATHEMATICS
# =============================================================================
def get_permutation_stats(activations, labels, num_permutations=1000, device="cuda"):
    N_samples = labels.shape[0]
    N_neurons = activations.shape[1]

    activations = activations.to(device)
    labels = labels.to(device)

    A_centered = activations - activations.mean(dim=0, keepdim=True)
    A_norm = A_centered / (torch.linalg.norm(A_centered, dim=0, keepdim=True) + 1e-8)
    
    y_centered = labels.float() - labels.float().mean()
    y_norm = y_centered / (torch.linalg.norm(y_centered) + 1e-8)
    
    r_real = (A_norm * y_norm.unsqueeze(1)).sum(dim=0)
    
    r_permutations = torch.zeros((num_permutations, N_neurons), device=device)
    
    for i in range(num_permutations):
        idx = torch.randperm(N_samples, device=device)
        y_perm = labels.float()[idx]
        
        y_perm_centered = y_perm - y_perm.mean()
        y_perm_norm = y_perm_centered / (torch.linalg.norm(y_perm_centered) + 1e-8)
        
        r_permutations[i] = (A_norm * y_perm_norm.unsqueeze(1)).sum(dim=0)
        
    mean_noise = r_permutations.mean(dim=0)
    std_noise = r_permutations.std(dim=0)
    
    z_scores = (r_real - mean_noise) / (std_noise + 1e-8)
    count_extreme = (torch.abs(r_permutations) >= torch.abs(r_real)).sum(dim=0)
    p_values = count_extreme.float() / num_permutations
    
    return r_real, z_scores, p_values

def aggregate_correlations(subject_r_tensors):
    stacked_r = torch.stack(subject_r_tensors)
    z_transformed = 0.5 * torch.log((1 + stacked_r) / (1 - stacked_r + 1e-8))
    mean_z = torch.mean(z_transformed, dim=0)
    grand_mean_r = (torch.exp(2 * mean_z) - 1) / (torch.exp(2 * mean_z) + 1)
    return grand_mean_r

def extract_and_pool_latents(model, sae, dataloader, layer, device):
    all_z, all_y, all_ys = [], [], [] 

    def capture_hook(module, input, output):
        with torch.no_grad():
            _, z_sparse = sae(output)
            all_z.append(z_sparse.cpu())

    hook_handle = model.feature.blocks[layer].mlp.fc1.register_forward_hook(capture_hook)

    with torch.no_grad():
        for batch in tqdm.tqdm(dataloader, desc="Extracting & Max-Pooling"):
            x = batch[0].to(device)
            model(x)
            all_y.append(batch[1].cpu())
            if len(batch) > 2:
                all_ys.append(batch[2].cpu())

    hook_handle.remove()

    sparse_z = torch.cat(all_z, dim=0)
    labels = torch.cat(all_y, dim=0)
    subject_ids = torch.cat(all_ys, dim=0) if all_ys else None
    
    max_z = torch.max(sparse_z, dim=1).values
    
    return max_z, sparse_z, labels, subject_ids

def process_subject_correlations(subj_str, max_z, sparse_z, labels, config, master_run_dir, device, apply_filter=True):
    ds_type = config['experiment']['dataset_type']
    p_filter = config['statistics']['p_filter']
    num_perms = config['statistics']['num_permutations']
    
    print(f"Calculating Permutation Stats for Subject {subj_str}...")
    
    with torch.no_grad():
        r_real, z_scores, p_values = get_permutation_stats(max_z, labels, num_perms, device)
    
    num_neurons = sparse_z.shape[-1]
    
    pt_dir = master_run_dir / "tensors"
    pt_dir.mkdir(parents=True, exist_ok=True)
    
    # Save base states
    torch.save({'activations': sparse_z, 'labels': labels}, pt_dir / f"activations_sub_{subj_str}.pt")
    torch.save({'r_real': r_real.cpu(), 'z_scores': z_scores.cpu(), 'p_values': p_values.cpu()}, 
               pt_dir / f"{ds_type}_correlations_sub_{subj_str}.pt")
    
    # Math: W(Z, Y) - P-value thresholded Pearson correlation vector
    r_filtered = r_real.clone().cpu()
    if apply_filter and p_filter is not None:
        mask = p_values.cpu() >= p_filter
        r_filtered[mask] = 0.0
        
    csv_dir = master_run_dir / "csv_exports"
    csv_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame({
        'neuron_ID': range(num_neurons),
        'pearson_r': r_real.cpu().numpy(),
        'z_score': z_scores.cpu().numpy(),
        'p_values': p_values.cpu().numpy()
    }).sort_values(by='pearson_r', ascending=False)
    
    df.to_csv(csv_dir / f"{ds_type}_correlations_sub_{subj_str}.csv", index=False)
    
    return r_filtered

# =============================================================================
# RESOLVER UTILITY
# =============================================================================
def resolve_checkpoint_path(ckpt_root: Path, exp_name: str, target_filename: str, specific_run: str = None) -> Path:
    base_dir = ckpt_root / exp_name
    if not base_dir.exists():
        raise FileNotFoundError(f"Source experiment directory not found: {base_dir}")

    if specific_run:
        target_dir = base_dir / specific_run
    else:
        subdirs = [d for d in base_dir.iterdir() if d.is_dir()]
        if not subdirs:
            raise FileNotFoundError(f"No run directories found in {base_dir}")
        target_dir = sorted(subdirs, key=lambda x: x.name)[-1]

    full_path = target_dir / target_filename
    if not full_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {full_path}")
    return full_path

# =============================================================================
# EXPERIMENT PIPELINES
# =============================================================================

def run_cross_subject_pipeline(config, master_run_dir, subjects, processed_base, device):
    layer = config['base_model']['layer_to_extract']
    ckpt_root = Path(config['data']['checkpoints_root'])
    prefix = config['data'].get('subject_prefix', 'EC')
    arch = config['sae_architecture']
    train_version = config['experiment'].get('train_version', 'v1')
    corr_type = config['experiment'].get('correlation_type', 'standard')
    
    # Peek at the first subject to dynamically determine matrix shapes
    first_subj_str = str(subjects[0]).replace(prefix, "")
    first_subj_dir = processed_base / f"{prefix}{int(first_subj_str):02d}"
    train_ds, _, _ = get_subject_datasets(first_subj_dir)
    data_channels, data_time_steps = train_ds[0][0].shape

    # 1. Load Cross-Subject Model
    labram_ckpt = resolve_checkpoint_path(ckpt_root, config['base_model']['source_exp_name'], "LaBraM_ecog_cross.ckpt")
    labram_base_path = config.get('base_model', {}).get('pretrained_path', './pretrained_models/labram-base.pth')
    backbone = LitEEGPTCausal.load_pretrained_model(labram_base_path, device=device)
    
    model = LitEEGPTCausal(channels=data_channels, time_steps=data_time_steps, feature_model=backbone)
    model.load_state_dict(torch.load(labram_ckpt, map_location=device).get("state_dict", torch.load(labram_ckpt, map_location=device)))
    model.eval().requires_grad_(False).to(device)
    
    # 2. Load SAE
    input_dim = model.feature.blocks[layer].mlp.fc1.out_features
    hidden_dim = input_dim * arch['expansion_factor']
    
    if arch['model_type'] == "AnthropicTopK":
        sae = AnthropicTopK_SAE(d_in=input_dim, d_hidden=hidden_dim, k=arch['top_k_final'])
        total_k = arch['top_k_final']
    elif arch['model_type'] == "HardRoutedPartition":
        sae = HardRoutedPartition_SAE(d_in=input_dim, d_hidden=hidden_dim, k_sub=arch['k_sub'], k_univ=arch['k_univ'], num_subject_dims=arch['num_subject_dims'])
        total_k = arch['k_sub'] + arch['k_univ']
    else:
        raise ValueError(f"Unknown SAE architecture: {arch['model_type']}")

    sae_ckpt = resolve_checkpoint_path(ckpt_root, arch['source_exp_name'], f"sae_cross_{train_version}.pth")
    checkpoint = torch.load(sae_ckpt, map_location=device)
    sae.load_state_dict(checkpoint.get('state_dict', checkpoint))
    if 'scale_factor' in checkpoint:
        sae.scale_factor.copy_(checkpoint['scale_factor'])
    sae.eval().requires_grad_(False).to(device)

    # 3. Handle Correlation Modes
    if corr_type in ['triplet_corr_mode_a', 'triplet_corr_mode_b', 'triplet_corr_version_b']:
        print(f"\n--- Initializing Cross-Subject Triplet Correlation ({corr_type.upper()}) ---")
        train_dataset = load_and_pool_cross_subjects(subjects, config['experiment']['dataset_type'], processed_base)
        dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=config['base_model']['batch_size'], shuffle=False, num_workers=config['hardware'].get('num_workers', 4))
        
        max_z, _, labels, subject_ids = extract_and_pool_latents(model, sae, dataloader, layer, device)
        unique_subjects = torch.unique(subject_ids)
        
        H = max_z.shape[-1]
        m_univ = torch.ones(H, device=device)
        
        if corr_type == 'triplet_corr_mode_a':
            if arch['model_type'] == 'HardRoutedPartition':
                H_sub = arch.get('num_subject_dims', 0)
                m_univ[:H_sub] = 0
            else:
                print("[WARNING] Mode A requested, but SAE is not HardRoutedPartition. Masking skipped.")

        # Pre-compute population metrics
        w_pop = torch.zeros(H, device=device)
        if corr_type in ['triplet_corr_mode_b', 'triplet_corr_version_b']:
            r_pop, _, p_pop = get_permutation_stats(max_z, labels, config['statistics']['num_permutations'], device)
            w_pop = r_pop.clone()
            if config['statistics']['p_filter'] is not None:
                w_pop[p_pop >= config['statistics']['p_filter']] = 0.0

        w_scrubbed_list = []
        
        for s in unique_subjects:
            print(f"Scrubbing Local Trajectory for Subject {int(s.item())}...")
            s_mask = (subject_ids == s)
            
            # --- MODE A: Masked Zero-Shot ---
            if corr_type == 'triplet_corr_mode_a':
                z_s = max_z[s_mask] * m_univ.unsqueeze(0)
                y_s = labels[s_mask]
                
                r_local, _, p_local = get_permutation_stats(z_s, y_s, config['statistics']['num_permutations'], device)
                w_local = r_local.clone()
                if config['statistics']['p_filter'] is not None: w_local[p_local >= config['statistics']['p_filter']] = 0.0
                
                pop_mask = (~s_mask)
                z_pop = max_z[pop_mask] * m_univ.unsqueeze(0)
                y_pop = labels[pop_mask]
                
                r_pop_s, _, p_pop_s = get_permutation_stats(z_pop, y_pop, config['statistics']['num_permutations'], device)
                w_pop_s = r_pop_s.clone()
                if config['statistics']['p_filter'] is not None: w_pop_s[p_pop_s >= config['statistics']['p_filter']] = 0.0
                
                v_bias = w_local - w_pop_s
                bias_norm_sq = torch.sum(v_bias**2) + 1e-8
                w_scrubbed = w_local - (torch.dot(w_local, v_bias) / bias_norm_sq) * v_bias
                w_scrubbed_list.append(w_scrubbed)
                
            # --- MODE B & VERSION B: Few-Shot Unmasked ---
            else:
                z_s = max_z[s_mask]
                y_s = labels[s_mask]
                
                r_local, _, p_local = get_permutation_stats(z_s, y_s, config['statistics']['num_permutations'], device)
                w_local = r_local.clone()
                if config['statistics']['p_filter'] is not None: w_local[p_local >= config['statistics']['p_filter']] = 0.0
                
                v_bias = w_local - w_pop
                bias_norm_sq = torch.sum(v_bias**2) + 1e-8
                w_few_shot = w_local - (torch.dot(w_local, v_bias) / bias_norm_sq) * v_bias
                
                save_path = master_run_dir / "tensors" / f"corr_steer_vector_sub_{int(s.item())}.pt"
                save_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Math: Norm(w_few_shot)
                v_steer = w_few_shot / (torch.norm(w_few_shot) + 1e-8)
                torch.save(v_steer, save_path)
                
        # Handle Zero-Shot Aggregation
        if corr_type == 'triplet_corr_mode_a':
            w_zero_shot = torch.stack(w_scrubbed_list).mean(dim=0)
            v_steer = w_zero_shot / (torch.norm(w_zero_shot) + 1e-8)
            
            for s in unique_subjects:
                save_path = master_run_dir / "tensors" / f"corr_steer_vector_sub_{int(s.item())}.pt"
                save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(v_steer, save_path)

    # Standard Correlation Processing
    else:
        all_subjects_r = []
        for subj in subjects:
            sub_str = str(subj).replace(prefix, "")
            print(f"\n--- Processing Cross-Subject Correlations for {prefix}{sub_str} ---")
            
            subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"
            train_ds, val_ds, test_ds = get_subject_datasets(subject_dir)
            
            ds_map = {'train': train_ds, 'val': val_ds, 'test': test_ds}
            target_ds = ds_map[config['experiment']['dataset_type']]
            dataloader = torch.utils.data.DataLoader(target_ds, batch_size=config['base_model']['batch_size'], shuffle=False)
            
            max_z, sparse_z, labels, _ = extract_and_pool_latents(model, sae, dataloader, layer, device)
            r_filtered = process_subject_correlations(sub_str, max_z, sparse_z, labels, config, master_run_dir, device)
            
            all_subjects_r.append(r_filtered)

        p_filter = config['statistics']['p_filter']
        mean_r = aggregate_correlations(all_subjects_r)
        
        agg_path = master_run_dir / "tensors" / f"mean_subjects_{subjects[0]}_{subjects[-1]}_p{p_filter}.pt"
        torch.save(mean_r, agg_path)
        print("\nAll subject cross-correlations and Grand Mean saved successfully.")


def run_intra_subject_pipeline(config, master_run_dir, subjects, processed_base, device):
    layer = config['base_model']['layer_to_extract']
    ckpt_root = Path(config['data']['checkpoints_root'])
    prefix = config['data'].get('subject_prefix', 'EC')
    arch = config['sae_architecture']
    train_version = config['experiment'].get('train_version', 'v1')

    for subj in subjects:
        sub_str = str(subj).replace(prefix, "")
        print(f"\n--- Processing Intra-Subject Correlations for {prefix}{sub_str} ---")
        
        subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"
        train_ds, val_ds, test_ds = get_subject_datasets(subject_dir)
        
        ds_map = {'train': train_ds, 'val': val_ds, 'test': test_ds}
        target_ds = ds_map[config['experiment']['dataset_type']]
        dataloader = torch.utils.data.DataLoader(target_ds, batch_size=config['base_model']['batch_size'], shuffle=False)
        
        sample_x, _ = target_ds[0]
        data_channels, data_time_steps = sample_x.shape
        
        labram_ckpt = resolve_checkpoint_path(ckpt_root, config['base_model']['source_exp_name'], f"LaBraM_ecog_{sub_str}.ckpt")
        labram_base_path = config.get('base_model', {}).get('pretrained_path', './pretrained_models/labram-base.pth')
        backbone = LitEEGPTCausal.load_pretrained_model(labram_base_path, device=device)
        
        model = LitEEGPTCausal(channels=data_channels, time_steps=data_time_steps, feature_model=backbone)
        model.load_state_dict(torch.load(labram_ckpt, map_location=device).get("state_dict", torch.load(labram_ckpt, map_location=device)))
        model.eval().requires_grad_(False).to(device)
        
        input_dim = model.feature.blocks[layer].mlp.fc1.out_features
        hidden_dim = input_dim * arch['expansion_factor']
        
        if arch['model_type'] == "AnthropicTopK":
            sae = AnthropicTopK_SAE(d_in=input_dim, d_hidden=hidden_dim, k=arch['top_k_final'])
            total_k = arch['top_k_final']
        elif arch['model_type'] == "HardRoutedPartition":
            sae = HardRoutedPartition_SAE(d_in=input_dim, d_hidden=hidden_dim, k_sub=arch['k_sub'], k_univ=arch['k_univ'], num_subject_dims=arch['num_subject_dims'])
            total_k = arch['k_sub'] + arch['k_univ']

        sae_ckpt = resolve_checkpoint_path(ckpt_root, arch['source_exp_name'], f"sae_sub_{sub_str}_{train_version}.pth")
        checkpoint = torch.load(sae_ckpt, map_location=device)
        sae.load_state_dict(checkpoint.get('state_dict', checkpoint))
        if 'scale_factor' in checkpoint:
            sae.scale_factor.copy_(checkpoint['scale_factor'])
        sae.eval().requires_grad_(False).to(device)

        max_z, sparse_z, labels, _ = extract_and_pool_latents(model, sae, dataloader, layer, device)
        process_subject_correlations(sub_str, max_z, sparse_z, labels, config, master_run_dir, device)


# =============================================================================
# ORCHESTRATOR
# =============================================================================

def main():
    config = parse_dynamic_config()
    device = torch.device(config['hardware']['device'])
    
    # 1. Initialize manager
    manager = ExperimentDataManager(config)
    
    # 2. Use the manager to define the base directory
    # Note: setup_workspace() typically returns (raw_base, processed_base, base_run_dir)
    raw_base, processed_base, base_run_dir = manager.setup_workspace()
    
    # 3. Derive parameters
    layer = config['base_model']['layer_to_extract']
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    arch = config['sae_architecture']
    total_k = (arch['k_sub'] + arch['k_univ']) if arch['model_type'] == 'HardRoutedPartition' else arch['top_k_final']
    
    # 4. Construct path anchored to base_run_dir (the manager's authoritative path)
    master_run_dir = base_run_dir / f"layer{layer}_k{total_k}_{timestamp}"
    master_run_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Master Export Directory: {master_run_dir}")

    # 5. Proceed with data preparation
    subjects = manager.discover_subjects(raw_base)
    manager.verify_and_prepare_data(raw_base, processed_base, subjects)
    
    try:
        if config['experiment']['type'] == "cross-subject":
            run_cross_subject_pipeline(config, master_run_dir, subjects, processed_base, device)
        elif config['experiment']['type'] in ["intra-subject", "cross-session"]:
            run_intra_subject_pipeline(config, master_run_dir, subjects, processed_base, device)
        else:
            raise ValueError(f"Unknown experiment type: {config['experiment']['type']}")
        
        print("\nNeuron Correlations Completed Successfully.")
    finally:
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()