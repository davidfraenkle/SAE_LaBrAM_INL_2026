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

import torch
import numpy as np
import tqdm
from pathlib import Path
import datetime

from src.utils.config_parser import parse_dynamic_config
from src.data_processing.data_manager import ExperimentDataManager
from src.data_processing.cross_loader import load_and_pool_cross_subjects
from src.utils.data import get_subject_datasets

from src.models.labram_fine_tuned import LitEEGPTCausal
from src.models.sae import AnthropicTopK_SAE, HardRoutedPartition_SAE

# =============================================================================
# RESOLVER UTILITIES (UPGRADED AUTO-LOCATOR)
# =============================================================================
def resolve_checkpoint_path(ckpt_root: Path, exp_name: str, target_filename: str, specific_run: str = None) -> Path:
    """Locates the target checkpoint, automatically searching subdirectories if needed."""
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

    # 1. Direct path check
    full_path = target_dir / target_filename
    
    # 2. Deep Search Auto-Locator
    if not full_path.exists():
        candidates = list(target_dir.rglob(target_filename))
        if candidates:
            print(f"[Auto-Locator] Found '{target_filename}' nested inside '{candidates[0].parent.name}/'. Auto-correcting path.")
            return candidates[0]
            
        raise FileNotFoundError(
            f"\n[STRICT ALIGNMENT ERROR] Checkpoint not found: {target_filename}\n"
            f"-> Searched in: {target_dir} (and all subfolders)\n"
            f"-> Please ensure `train_version` in your YAML precisely matches the file on disk."
        )
        
    return full_path

# =============================================================================
# CAA CORE MATHEMATICS
# =============================================================================

def compute_and_save_caa(z_features, target_mask, save_path: Path):
    mean_target = z_features[target_mask].mean(axis=0)
    mean_opp = z_features[~target_mask].mean(axis=0)
    
    steering_vector = mean_target - mean_opp
    
    magnitudes = np.abs(steering_vector)
    sorted_active_idx = np.argsort(-magnitudes)
    
    top_10_idx = sorted_active_idx[:10]
    group_impact = np.sum(magnitudes[top_10_idx])
    
    metrics = {
        'mean_shap': steering_vector, 
        'mean_target': mean_target,
        'mean_opp': mean_opp,
        'sorted_idx': sorted_active_idx,
        'group_idx': top_10_idx,
        'group_impact': group_impact,
        'group_length': len(sorted_active_idx)
    }
    
    np.savez(file=save_path, **metrics)
    return steering_vector

def extract_sae_latents(model, sae, dataloader, layer, device, time_agg='mean'):
    all_z, all_y, all_ys = [], [], [] 

    def capture_hook(module, input, output):
        with torch.no_grad():
            _, z_sparse = sae(output)
            all_z.append(z_sparse.cpu().numpy())

    hook_handle = model.feature.blocks[layer].mlp.fc1.register_forward_hook(capture_hook)

    with torch.no_grad():
        for batch in tqdm.tqdm(dataloader, desc="Extracting Sparse Latents"):
            x = batch[0].to(device)
            model(x)
            all_y.append(batch[1].cpu().numpy())
            if len(batch) > 2:
                all_ys.append(batch[2].cpu().numpy())

    hook_handle.remove()

    Z_features = np.concatenate(all_z, axis=0)
    Y_labels = np.concatenate(all_y, axis=0)
    Ys_labels = np.concatenate(all_ys, axis=0) if all_ys else None

    if len(Z_features.shape) > 2:
        if time_agg == 'mean':
            Z_features = Z_features.mean(axis=1)
        elif time_agg == 'max':
            Z_features = Z_features.max(axis=1)
        else:
            raise ValueError(f"time_agg {time_agg} not supported.")

    assert Z_features.sum() != 0, "Error: Z_features are completely zero."
    return Z_features, Y_labels, Ys_labels

# =============================================================================
# EXPERIMENT PIPELINES
# =============================================================================

def run_cross_subject_caa(config, master_run_dir, subjects, processed_base, device):
    layer = config['base_model']['layer_to_extract']
    arch = config['sae_architecture']
    time_agg = config['experiment'].get('time_aggregation', 'mean')
    batch_size = config['base_model']['batch_size']
    train_version = config['experiment'].get('train_version', 'v1')
    steering_type = config['experiment'].get('steering_type', 'caa')
    ckpt_root = Path(config['data']['checkpoints_root'])
    
    print(f"--- Initializing Cross-Subject Pipeline ({steering_type.upper()}) ---")
    
    train_dataset = load_and_pool_cross_subjects(subjects, 'train', processed_base)
    dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=config['hardware'].get('num_workers', 4))
    
    sample_x = train_dataset[0][0]
    data_channels, data_time_steps = sample_x.shape
    
    labram_ckpt = resolve_checkpoint_path(ckpt_root, config['base_model']['source_exp_name'], "LaBraM_ecog_cross.ckpt")
    labram_base_path = config.get('base_model', {}).get('pretrained_path', './pretrained_models/labram-base.pth')
    backbone = LitEEGPTCausal.load_pretrained_model(labram_base_path, device=device)

    model = LitEEGPTCausal(channels=data_channels, time_steps=data_time_steps, feature_model=backbone)
    model.load_state_dict(torch.load(labram_ckpt, map_location=device).get("state_dict", torch.load(labram_ckpt, map_location=device)))
    model.eval().requires_grad_(False).to(device)
    
    input_dim = model.feature.blocks[layer].mlp.fc1.out_features
    hidden_dim = input_dim * arch['expansion_factor']
    
    if arch['model_type'] == "AnthropicTopK":
        sae = AnthropicTopK_SAE(d_in=input_dim, d_hidden=hidden_dim, k=arch['top_k_final'])
    elif arch['model_type'] == "HardRoutedPartition":
        sae = HardRoutedPartition_SAE(d_in=input_dim, d_hidden=hidden_dim, k_sub=arch['k_sub'], k_univ=arch['k_univ'], num_subject_dims=arch['num_subject_dims'])
    else:
        raise ValueError(f"Unknown SAE architecture: {arch['model_type']}")

    sae_ckpt = resolve_checkpoint_path(ckpt_root, arch['source_exp_name'], f"sae_cross_{train_version}.pth")
    checkpoint = torch.load(sae_ckpt, map_location=device)
    sae.load_state_dict(checkpoint.get('state_dict', checkpoint))
    if 'scale_factor' in checkpoint:
        sae.scale_factor.copy_(checkpoint['scale_factor'])
    sae.eval().requires_grad_(False).to(device)

    Z_features, Y_labels, Ys_labels = extract_sae_latents(model, sae, dataloader, layer, device, time_agg)

    # =========================================================================
    # TRIPLET ORTHOGONAL SCRUBBING LOGIC
    # =========================================================================
    if steering_type in ['triplet_mode_a', 'triplet_mode_b', 'triplet_version_b']:
        unique_tasks = np.unique(Y_labels)
        unique_subjects = np.unique(Ys_labels)
        H = Z_features.shape[-1]
        
        # Determine Universal Masking 
        m_univ = np.ones(H)
        if steering_type == 'triplet_mode_a':
            if arch['model_type'] == 'HardRoutedPartition':
                H_sub = arch.get('num_subject_dims', 0)
                m_univ[:H_sub] = 0
            else:
                print("[WARNING] Mode A requested, but SAE is not HardRoutedPartition. Masking skipped.")

        for task_dim in unique_tasks:
            
            # --- MODE A: Masked Zero-Shot ---
            if steering_type == 'triplet_mode_a':
                v_scrubbed_list = []
                for s in unique_subjects:
                    s_mask = (Ys_labels == s)
                    z_s = Z_features[s_mask] * m_univ
                    y_s = Y_labels[s_mask]
                    
                    if np.sum(y_s == task_dim) == 0 or np.sum(y_s != task_dim) == 0: continue
                    
                    mu_target_s = z_s[y_s == task_dim].mean(axis=0)
                    mu_opp_s = z_s[y_s != task_dim].mean(axis=0)
                    v_local_s = mu_target_s - mu_opp_s
                    
                    pop_mask = (~s_mask) & (Y_labels == task_dim)
                    if np.sum(pop_mask) == 0: continue
                    mu_pop_target = Z_features[pop_mask].mean(axis=0) * m_univ
                    
                    # Orthogonal Scrubbing Math
                    v_bias_s = mu_target_s - mu_pop_target
                    bias_norm_sq = np.sum(v_bias_s**2) + 1e-8
                    v_scrubbed_s = v_local_s - (np.dot(v_local_s, v_bias_s) / bias_norm_sq) * v_bias_s
                    v_scrubbed_list.append(v_scrubbed_s)
                    
                if not v_scrubbed_list: continue
                v_zero_shot = np.mean(v_scrubbed_list, axis=0)
                
                # Save the same zero-shot vector into every subject's slot for seamless downstream loading
                for s in unique_subjects:
                    save_path = master_run_dir / f"subject_{int(s):02d}_dim{task_dim}.npz"
                    np.savez(file=save_path, mean_shap=v_zero_shot, group_length=-1)
                print(f"Saved Mode A Zero-Shot Vectors for Task {task_dim}")
                
            # --- MODE B & VERSION B: Few-Shot Unmasked ---
            else: 
                for s in unique_subjects:
                    s_mask = (Ys_labels == s)
                    z_s = Z_features[s_mask]
                    y_s = Y_labels[s_mask]
                    
                    if np.sum(y_s == task_dim) == 0 or np.sum(y_s != task_dim) == 0: continue
                    
                    mu_target_s = z_s[y_s == task_dim].mean(axis=0)
                    mu_opp_s = z_s[y_s != task_dim].mean(axis=0)
                    v_local = mu_target_s - mu_opp_s
                    
                    pop_mask = (~s_mask) & (Y_labels == task_dim)
                    if np.sum(pop_mask) == 0: continue
                    mu_pop_target = Z_features[pop_mask].mean(axis=0)
                    
                    # Orthogonal Scrubbing Math
                    v_bias = mu_target_s - mu_pop_target
                    bias_norm_sq = np.sum(v_bias**2) + 1e-8
                    v_few_shot = v_local - (np.dot(v_local, v_bias) / bias_norm_sq) * v_bias
                    
                    save_path = master_run_dir / f"subject_{int(s):02d}_dim{task_dim}.npz"
                    np.savez(file=save_path, mean_shap=v_few_shot, group_length=-1)
                print(f"Saved Few-Shot ({steering_type.upper()}) Vectors for Task {task_dim}")

    # =========================================================================
    # STANDARD CAA (Identity)
    # =========================================================================
    else: 
        unique_subjects = np.unique(Ys_labels)
        for subj in unique_subjects:
            mask_target = (Ys_labels == subj)
            save_path = master_run_dir / f"subject_{int(subj):02d}_cross-subject_{time_agg}.npz"
            compute_and_save_caa(Z_features, mask_target, save_path)
            print(f"Saved Cross-Subject Identity Vector for Subject {int(subj):02d}")


def run_intra_subject_caa(config, master_run_dir, subjects, processed_base, device):
    layer = config['base_model']['layer_to_extract']
    arch = config['sae_architecture']
    time_agg = config['experiment'].get('time_aggregation', 'mean')
    batch_size = config['base_model']['batch_size']
    prefix = config['data'].get('subject_prefix', 'EC')
    train_version = config['experiment'].get('train_version', 'v1')
    ckpt_root = Path(config['data']['checkpoints_root'])

    print("--- Initializing Intra-Subject Standard Task CAA Pipeline ---")
    
    for subj in subjects:
        sub_str = str(subj).replace(prefix, "")
        print(f"\nProcessing Task CAAs for Subject {prefix}{sub_str}...")
        
        subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"
        train_ds, _, _ = get_subject_datasets(subject_dir)
        dataloader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=False)
        
        sample_x, _ = train_ds[0]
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
        elif arch['model_type'] == "HardRoutedPartition":
            sae = HardRoutedPartition_SAE(d_in=input_dim, d_hidden=hidden_dim, k_sub=arch['k_sub'], k_univ=arch['k_univ'], num_subject_dims=arch['num_subject_dims'])
        else:
            raise ValueError(f"Unknown SAE architecture: {arch['model_type']}")

        sae_ckpt = resolve_checkpoint_path(ckpt_root, arch['source_exp_name'], f"sae_sub_{sub_str}_{train_version}.pth")
        checkpoint = torch.load(sae_ckpt, map_location=device)
        sae.load_state_dict(checkpoint.get('state_dict', checkpoint))
        if 'scale_factor' in checkpoint:
            sae.scale_factor.copy_(checkpoint['scale_factor'])
        sae.eval().requires_grad_(False).to(device)

        Z_features, Y_labels, _ = extract_sae_latents(model, sae, dataloader, layer, device, time_agg)

        unique_tasks = np.unique(Y_labels)
        for task_dim in unique_tasks:
            mask_target = (Y_labels == task_dim)
            save_path = master_run_dir / f"subject_{sub_str}_dim{task_dim}.npz"
            
            compute_and_save_caa(Z_features, mask_target, save_path)
            
        print(f"Saved {len(unique_tasks)} Task Vectors for Subject {prefix}{sub_str}")

# =============================================================================
# ORCHESTRATOR
# =============================================================================

def main():
    config = parse_dynamic_config()
    device = torch.device(config['hardware']['device'])
    
    # 1. Initialize manager to get authoritative workspace paths
    manager = ExperimentDataManager(config)
    raw_base, processed_base, base_run_dir = manager.setup_workspace()
    
    # 2. Derive parameters
    layer = config['base_model']['layer_to_extract']
    arch = config['sae_architecture']
    total_k = (arch['k_sub'] + arch['k_univ']) if arch['model_type'] == 'HardRoutedPartition' else arch['top_k_final']
    
    # 3. Create a clean, flat directory anchored to the manager's base_run_dir
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    master_run_dir = base_run_dir / f"layer{layer}_k{total_k}_{timestamp}"
    master_run_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Master Export Directory: {master_run_dir}")

    # 4. Data discovery and preparation
    subjects = manager.discover_subjects(raw_base)
    manager.verify_and_prepare_data(raw_base, processed_base, subjects)

    try:
        # Triplet steering requires population statistics (Cross-Subject)
        if config['experiment']['type'] == "cross-subject":
            run_cross_subject_caa(config, master_run_dir, subjects, processed_base, device)
        elif config['experiment']['type'] in ["intra-subject", "cross-session"]:
            run_intra_subject_caa(config, master_run_dir, subjects, processed_base, device)
        else:
            raise ValueError(f"Unknown experiment type: {config['experiment']['type']}")
            
        print("\nCAA Generation Completed Successfully.")
    finally:
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()