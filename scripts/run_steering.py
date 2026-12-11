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
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
import datetime
import shutil
from sklearn.metrics import roc_auc_score

from src.utils.config_parser import parse_dynamic_config
from src.data_processing.data_manager import ExperimentDataManager
from src.utils.data import get_subject_datasets

from src.models.labram_fine_tuned import LitEEGPTCausal
from src.models.sae import AnthropicTopK_SAE, HardRoutedPartition_SAE

import importlib

# =============================================================================
# RESOLVER UTILITIES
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

def is_valid_vector_dir(d: Path) -> bool:
    """Checks if a directory actually contains vector files to prevent empty-folder crashes."""
    has_npz = any(d.glob("*.npz"))
    has_pt = any(d.glob("*.pt"))
    has_tensors = any((d / "tensors").glob("*.pt")) if (d / "tensors").exists() else False
    return has_npz or has_pt or has_tensors

# =============================================================================
# STEERING VECTOR GENERATORS
# =============================================================================

from src.caa_vector_pure import get_caa_vector 

def get_topk_vector(sae, sub_str, config, total_k, device):
    params = config['steering_params']
    layer = config['base_model']['layer_to_extract']
    ds_type = config['experiment']['dataset_type']
    ckpt_root = Path(config['data']['checkpoints_root'])
    arch_type = config['sae_architecture']['model_type']
    
    vector_dir = ckpt_root / f"{params['correlations_exp_name']}_{arch_type}"
    runs = sorted([d for d in vector_dir.iterdir() if d.is_dir() and f"layer{layer}_k{total_k}" in d.name and is_valid_vector_dir(d)])
    
    file_path = runs[-1] / "tensors" / f"{ds_type}_correlations_sub_{sub_str}.pt"
    df = torch.load(file_path, map_location=device, weights_only=True)
    z_scores = df['z_scores']

    k = params['topk_neurons']
    k_type = params['direction']

    if k_type == 'pos':
        _, idx = z_scores.topk(k)
    elif k_type == 'neg':
        _, idx = (-z_scores).topk(k)
    elif k_type == 'abs':
        _, idx = torch.abs(z_scores).topk(k)
    else:
        raise ValueError(f"Unknown topk direction: {k_type}")

    filtered_z = z_scores[idx]
    weights_sae = sae.decoder.weight[:, idx]
    steering_vector = (weights_sae * filtered_z).sum(dim=1).detach().clone()
    
    return steering_vector, k

def get_triplet_corr_vector(sae, sub_str, config, total_k, device):
    params = config['steering_params']
    layer = config['base_model']['layer_to_extract']
    ckpt_root = Path(config['data']['checkpoints_root'])
    arch_type = config['sae_architecture']['model_type']
    
    vector_dir = ckpt_root / f"{params['correlations_exp_name']}_{arch_type}"
    runs = sorted([d for d in vector_dir.iterdir() if d.is_dir() and f"layer{layer}_k{total_k}" in d.name and is_valid_vector_dir(d)])
    
    if not runs:
        raise FileNotFoundError(f"No valid Correlation runs found in {vector_dir}")
        
    file_path = runs[-1] / "tensors" / f"corr_steer_vector_sub_{int(sub_str)}.pt"
    v_steer = torch.load(file_path, map_location=device, weights_only=True)
    steering_vector = (sae.decoder.weight @ v_steer.unsqueeze(-1)).squeeze()
    
    return steering_vector, -1 

def get_cross_align_vector(sae, subjects, config, total_k, device):
    params = config['steering_params']
    layer = config['base_model']['layer_to_extract']
    ckpt_root = Path(config['data']['checkpoints_root'])
    arch_type = config['sae_architecture']['model_type']
    
    vector_dir = ckpt_root / f"{params['correlations_exp_name']}_{arch_type}"
    runs = sorted([d for d in vector_dir.iterdir() if d.is_dir() and f"layer{layer}_k{total_k}" in d.name and is_valid_vector_dir(d)])
    
    file_path = runs[-1] / "tensors" / f"mean_subjects_{subjects[0]}_{subjects[-1]}_p{params['p_filter']}.pt"
    r_val = torch.load(file_path, map_location=device, weights_only=True)

    weights_sae = sae.decoder.weight
    steering_vector = (weights_sae * r_val).sum(dim=1).detach().clone()
    
    return steering_vector, -1

def get_vanilla_vector(sae, config, device):
    target_ids = config['steering_params']['target_neuron_ids']
    if isinstance(target_ids, int):
        target_ids = [target_ids]
        
    extracted_vectors = sae.decoder.weight[:, target_ids]
    steering_vector = extracted_vectors.sum(dim=1).detach().clone().to(device)
    
    return steering_vector, len(target_ids)

# =============================================================================
# HOOK MECHANICS
# =============================================================================

def apply_universal_steering_hook(model, layer, steering_vector, alpha):
    def injection_hook(module, input, output):
        # FIX: Ensure vector is on the exact same device/dtype as the output
        steer_vec = steering_vector.to(device=output.device, dtype=output.dtype)
        
        norm_output = torch.norm(output, dim=-1, keepdim=True)
        norm_vecteur = torch.norm(steer_vec, dim=-1, keepdim=True)
        
        vecteur_ajuste = (steer_vec / (norm_vecteur + 1e-5)) * norm_output
        return output + (alpha * vecteur_ajuste)

    return model.feature.blocks[layer].mlp.fc1.register_forward_hook(injection_hook)


def apply_zero_scrubbing_hook(model, layer, sae, num_subject_dims, alpha):
    """
    Surgically removes subject dimensions by extracting the delta vector 
    and subtracting it from the lossless original output.
    """
    def injection_hook(module, input, output):
        with torch.no_grad():
            # 1. Encode into sparse latent space
            z_original = sae.encode(output)
            
            # 2. Create a scrubbed copy
            z_scrubbed = z_original.clone()
            z_scrubbed[..., :num_subject_dims] = 0.0
            
            # 3. FIX: Calculate the exact shift (Delta) caused by the scrub
            # This isolates ONLY the removed features, avoiding SAE reconstruction loss
            x_original_recon = sae.decode(z_original)
            x_scrubbed_recon = sae.decode(z_scrubbed)
            delta_scrub = x_scrubbed_recon - x_original_recon
            
            # 4. Apply the pure delta to the original lossless output
            return output + (alpha * delta_scrub)

    return model.feature.blocks[layer].mlp.fc1.register_forward_hook(injection_hook)


def apply_noisy_scrubbing_hook(model, layer, sae, noisy_neuron_indices, alpha):
    """
    Linearly dampens noisy features based on alpha.
    """
    def injection_hook(module, input, output):
        with torch.no_grad():
            # FIX: Ensure indices are a tensor on the correct device
            if not isinstance(noisy_neuron_indices, torch.Tensor):
                indices = torch.tensor(noisy_neuron_indices, device=output.device)
            else:
                indices = noisy_neuron_indices.to(output.device)

            z_original = sae.encode(output)
            z_scrubbed = z_original.clone()
            
            # Linearly dampen the noisy features (alpha=1.0 mutes them completely)
            z_scrubbed[..., indices] *= (1.0 - alpha)
            
            # FIX: Calculate pure delta to prevent flatlining and error injection
            x_original_recon = sae.decode(z_original)
            x_scrubbed_recon = sae.decode(z_scrubbed)
            delta_scrub = x_scrubbed_recon - x_original_recon
            
            # FIX: Add delta to the original output
            return output + delta_scrub

    return model.feature.blocks[layer].mlp.fc1.register_forward_hook(injection_hook)
# =============================================================================
# EVALUATION ENGINE
# =============================================================================

def evaluate_logits(model, dataloader, device):
    all_logits, all_labels = [], []
    
    with torch.no_grad():
        for batch in dataloader:
            x, y = batch[0].to(device), batch[1].to(device)
            _, out = model(x)
            all_logits.append(out.detach())
            all_labels.append(y.detach())
            
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    preds = logits.argmax(dim=-1)
    acc = (preds == labels).float().mean().item()
    
    probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    labels_np = labels.cpu().numpy()
    
    try:
        auc = roc_auc_score(labels_np, probs)
    except ValueError:
        auc = float('nan')
        
    return logits, preds, labels, acc, auc

def run_subject_steering(
    sub_str, config, subjects_list, master_run_dir,
    processed_base, device, prefix,
    all_dataloaders: dict | None = None,
    ):
    layer         = config['base_model']['layer_to_extract']
    steering_type = config['experiment']['steering_type']
    exp_type      = config['experiment'].get('type', 'intra-subject')
    alphas        = config['experiment']['alphas']
    ckpt_root     = Path(config['data']['checkpoints_root'])
    arch          = config['sae_architecture']
    train_version = config['experiment'].get('train_version', 'v1')
 
    print(f"\nEvaluating Subject {prefix}{sub_str} via {steering_type.upper()} steering...")


    # 1. Load Data
    subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"
    train_ds, val_ds, test_ds = get_subject_datasets(subject_dir)
    ds_map     = {'train': train_ds, 'val': val_ds, 'test': test_ds}
    split      = config['experiment']['dataset_type']
    dataloader = torch.utils.data.DataLoader(
        ds_map[split], batch_size=config['base_model']['batch_size'], shuffle=False
    )
    sample_x, _ = ds_map[split][0]
    data_channels, data_time_steps = sample_x.shape

    # 2. Load Base Model 
    base_exp_name = config['base_model']['source_exp_name']
    
    if not (ckpt_root / base_exp_name).exists():
        clean_name = base_exp_name.replace("_MonoSem", "").replace("_Baseline", "")
        if (ckpt_root / clean_name).exists():
            base_exp_name = clean_name

    if exp_type == "cross-subject":
        labram_ckpt = resolve_checkpoint_path(ckpt_root, base_exp_name, "LaBraM_ecog_cross.ckpt")
    else:
        labram_ckpt = resolve_checkpoint_path(ckpt_root, base_exp_name, f"LaBraM_ecog_{sub_str}.ckpt")

    labram_base_path = config.get('base_model', {}).get('pretrained_path', './pretrained_models/labram-base.pth')
    backbone = LitEEGPTCausal.load_pretrained_model(labram_base_path, device=device)
    
    model = LitEEGPTCausal(channels=data_channels, time_steps=data_time_steps, feature_model=backbone)
    model.load_state_dict(torch.load(labram_ckpt, map_location=device).get("state_dict", torch.load(labram_ckpt, map_location=device)))
    model.eval().requires_grad_(False).to(device)
    
    # 3. Load SAE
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
    
    # Auto-Locator handles finding it even if we just provide the raw filename
    if exp_type == "cross-subject":
        sae_ckpt = resolve_checkpoint_path(ckpt_root, arch['source_exp_name'], f"sae_cross_{train_version}.pth")
    else:
        sae_ckpt = resolve_checkpoint_path(ckpt_root, arch['source_exp_name'], f"sae_sub_{sub_str}_{train_version}.pth")
        
    checkpoint = torch.load(sae_ckpt, map_location=device)
    sae.load_state_dict(checkpoint.get('state_dict', checkpoint))
    if 'scale_factor' in checkpoint:
        sae.scale_factor.copy_(checkpoint['scale_factor'])
    sae.eval().requires_grad_(False).to(device)

    # 4. Generate Steering Vector based on Config Type
    if steering_type in ['caa', 'linear_probe',
                         'triplet_mode_a', 'triplet_mode_b', 'triplet_version_b']:
        s_vector, neuron_count = get_caa_vector(
            sae, sub_str, config, total_k, device,
            model=model,
            dataloader=dataloader,
            all_dataloaders=all_dataloaders,   # None is safe after first call
            use_mom=True,
            use_shrinkage=True,
            use_loso=True,
        )
    elif steering_type in ['triplet_corr_mode_a', 'triplet_corr_mode_b', 'triplet_corr_version_b']:
        s_vector, neuron_count = get_triplet_corr_vector(sae, sub_str, config, total_k, device)
    elif steering_type == 'zero_scrubbing':
        if arch['model_type'] != "HardRoutedPartition":
            raise ValueError("Zero Scrubbing requires the HardRoutedPartition architecture.")
        s_vector = None
        neuron_count = arch['num_subject_dims']
    elif steering_type == 'noisy_scrubbing':
        if 'subjects_per_feature' not in checkpoint:
            raise KeyError("Checkpoint missing 'subjects_per_feature'. Please re-save your SAE with this tensor.")
        
        counts = checkpoint['subjects_per_feature'].to(device)
        num_train_subjects = len(config['data']['train_subjects'])
        
        # Identify neurons that fire for more than 1 subject, but not ALL subjects
        noisy_mask = (counts > 1) & (counts < num_train_subjects)
        noisy_indices = torch.where(noisy_mask)[0]
        
        s_vector = None
        neuron_count = len(noisy_indices)
        print(f"-> Extracted {neuron_count} noisy feature indices for targeted scrubbing.")
    elif steering_type == 'topk':
        s_vector, neuron_count = get_topk_vector(sae, sub_str, config, total_k, device)
    elif steering_type == 'cross-align':
        s_vector, neuron_count = get_cross_align_vector(sae, subjects_list, config, total_k, device)
    elif steering_type == 'vanilla':
        s_vector, neuron_count = get_vanilla_vector(sae, config, device)
    else:
        raise ValueError(f"Unknown steering type: {steering_type}")

    # 5. Get Original Baseline
    orig_logits, orig_preds, labels, orig_acc, orig_auc = evaluate_logits(model, dataloader, device)
    
    total_num = orig_logits.shape[0]
    error_mask = orig_preds != labels
    error_pred = torch.where(error_mask)[0]
    error_num = error_pred.shape[0]
    true_num = total_num - error_num

    results = []

    # 6. Evaluate Across Alphas
    for alpha in alphas:
        if steering_type == 'zero_scrubbing':
            handle = apply_zero_scrubbing_hook(model, layer, sae, arch['num_subject_dims'], alpha)
        elif steering_type == 'noisy_scrubbing':
            handle = apply_noisy_scrubbing_hook(model, layer, sae, noisy_indices, alpha)
        else:
            handle = apply_universal_steering_hook(model, layer, s_vector, alpha)
        
        try:
            alpha_logits, steer_preds, _, steer_acc, steer_auc = evaluate_logits(model, dataloader, device)
        finally:
            handle.remove()

        kl_div = F.kl_div(
            F.log_softmax(alpha_logits, dim=-1),
            F.softmax(orig_logits, dim=-1),
            reduction='batchmean'
        ).item()
        
        steered_mask = steer_preds != labels
        error_steer = torch.where(steered_mask)[0]
        
        error_new = error_steer[~torch.isin(error_steer, error_pred)]
        error_fixed = error_pred[~torch.isin(error_pred, error_steer)]
        
        error_fixed_num = error_fixed.shape[0]
        error_new_num = error_new.shape[0]
        
        results.append({
            'subject': sub_str,
            'alpha': alpha,
            'steered_neurons_count': neuron_count,
            'orig_acc': orig_acc,
            'orig_auc': orig_auc,
            'steered_acc': steer_acc,
            'steered_auc': steer_auc,
            'acc_increase': steer_acc - orig_acc,
            'auc_increase': steer_auc - orig_auc,
            'kl_div': kl_div,
            'flip_pos_rate': error_fixed_num / (error_num + 1e-8),
            'flip_neg_rate': error_new_num / (true_num + 1e-8),
            'flip_net_rate': (error_fixed_num - error_new_num) / total_num,
            'new_FP': (labels[error_new] == 0).sum().item(),
            'new_FN': (labels[error_new] == 1).sum().item(),
            'fixed_FP': (labels[error_fixed] == 0).sum().item(),
            'fixed_FN': (labels[error_fixed] == 1).sum().item(),
        })

    # 7. Save Subject Metrics
    df = pd.DataFrame(results)
    save_file = master_run_dir / f"steering_metrics_sub_{sub_str}.csv"
    df.to_csv(save_file, index=False)
    print(f"Metrics saved to {save_file}")

# =============================================================================
# AUTO-LAUNCH GATEKEEPER
# =============================================================================

def ensure_vectors_exist(config, subjects, processed_base, device):
    steering_type = config['experiment']['steering_type']
    ckpt_root = Path(config['data']['checkpoints_root'])
    exp_type = config['experiment'].get('type', 'intra-subject')
    layer = config['base_model']['layer_to_extract']
    arch = config['sae_architecture']
    total_k = arch['k_sub'] + arch['k_univ'] if arch['model_type'] == 'HardRoutedPartition' else arch['top_k_final']
    arch_type = arch['model_type']

    if steering_type in ['caa', 'linear_probe', 'triplet_mode_a', 'triplet_mode_b', 'triplet_version_b']:
        params = config['steering_params']
        vector_dir = ckpt_root / f"{params['source_exp_name']}_{arch_type}"
        
        runs = []
        if vector_dir.exists():
            runs = [d for d in vector_dir.iterdir() if d.is_dir() and f"layer{layer}_k{total_k}" in d.name and is_valid_vector_dir(d)]

        if not runs:
            print(f"\n[Gatekeeper] Valid {steering_type.upper()} vectors not found for {arch_type}. Triggering generation...")
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            caa_run_dir = vector_dir / f"layer{layer}_k{total_k}_{timestamp}"
            caa_run_dir.mkdir(parents=True, exist_ok=True)

            import scripts.run_caa as run_caa
            if exp_type == "cross-subject":
                run_caa.run_cross_subject_caa(config, caa_run_dir, subjects, processed_base, device)
            else:
                run_caa.run_intra_subject_caa(config, caa_run_dir, subjects, processed_base, device)
            print("[Gatekeeper] CAA generation complete. Resuming steering...\n")

    elif steering_type in ['topk', 'cross-align', 'triplet_corr_mode_a', 'triplet_corr_mode_b', 'triplet_corr_version_b']:
        params = config['steering_params']
        vector_dir = ckpt_root / f"{params['correlations_exp_name']}_{arch_type}"
        
        runs = []
        if vector_dir.exists():
            runs = [d for d in vector_dir.iterdir() if d.is_dir() and f"layer{layer}_k{total_k}" in d.name and is_valid_vector_dir(d)]

        if not runs:
            print(f"\n[Gatekeeper] Valid correlation tensors not found for {arch_type}. Triggering generation...")
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            corr_run_dir = vector_dir / f"layer{layer}_k{total_k}_{timestamp}"
            corr_run_dir.mkdir(parents=True, exist_ok=True)

            import scripts.run_correlations as run_corr
            if exp_type == "cross-subject":
                run_corr.run_cross_subject_pipeline(config, corr_run_dir, subjects, processed_base, device)
            else:
                run_corr.run_intra_subject_pipeline(config, corr_run_dir, subjects, processed_base, device)
            print("[Gatekeeper] Correlation generation complete. Resuming steering...\n")

    elif steering_type in ['zero_scrubbing','noisy_scrubbing']:
        print("\n[Gatekeeper] ZERO_SCRUBBING mode selected. Bypassing vector generation.")
        return
        
    

# =============================================================================
# ORCHESTRATOR
# =============================================================================

def main():
    config = parse_dynamic_config()
    device = torch.device(config['hardware']['device'])
 
    manager = ExperimentDataManager(config)
    raw_base, processed_base, base_run_dir = manager.setup_workspace()
 
    layer         = config['base_model']['layer_to_extract']
    steering_type = config['experiment']['steering_type']
    arch          = config['sae_architecture']
    total_k       = (arch['k_sub'] + arch['k_univ']) \
                    if arch['model_type'] == 'HardRoutedPartition' \
                    else arch['top_k_final']
 
    import datetime
    timestamp      = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    master_run_dir = base_run_dir / f"{steering_type}_layer{layer}_k{total_k}_{timestamp}"
    master_run_dir.mkdir(parents=True, exist_ok=True)
 
    subjects = manager.discover_subjects(raw_base)
    manager.verify_and_prepare_data(raw_base, processed_base, subjects)
    ensure_vectors_exist(config, subjects, processed_base, device)
 
    prefix = manager.prefix
    split  = config['experiment']['dataset_type']
    batch  = config['base_model']['batch_size']
 
    # Build all_dataloaders once so subjects don't re-load each other's data
    # on every call.  Keys match the sub_str format used inside get_caa_vector.
    all_dataloaders: dict | None = None
    if steering_type in ['caa', 'linear_probe',
                         'triplet_mode_a', 'triplet_mode_b', 'triplet_version_b']:
        all_dataloaders = {}
        for subj in subjects:
            sub_id  = str(subj).replace(prefix, "")
            sub_dir = processed_base / f"{prefix}{int(sub_id):02d}"
            _, _, test_ds = get_subject_datasets(sub_dir)   # adjust split as needed
            all_dataloaders[sub_id] = torch.utils.data.DataLoader(
                test_ds, batch_size=batch, shuffle=False
            )
 
    try:
        for subj in subjects:
            sub_str = str(subj).replace(prefix, "")
            run_subject_steering(
                sub_str=sub_str,
                config=config,
                subjects_list=subjects,
                master_run_dir=master_run_dir,
                processed_base=processed_base,
                device=device,
                prefix=prefix,
                all_dataloaders=all_dataloaders,   # <-- pass through
            )
        print("\nSteering Evaluation Completed Successfully.")
    finally:
        torch.cuda.empty_cache()
 
 
if __name__ == "__main__":
    main()