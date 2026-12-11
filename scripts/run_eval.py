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
import tqdm
from pathlib import Path
import datetime

from src.utils.config_parser import parse_dynamic_config
from src.data_processing.data_manager import ExperimentDataManager
from src.utils.data import get_subject_datasets
from src.utils.eval import SAEWrapper 

from src.models.labram_fine_tuned import LitEEGPTCausal
from src.models.sae import AnthropicTopK_SAE, HardRoutedPartition_SAE

# =============================================================================
# EVALUATION METRICS CORE
# =============================================================================

def compute_sae_completeness(sae, activations):
    sae.eval()
    with torch.no_grad():
        recons, z_sparse = sae(activations)

    mse = F.mse_loss(recons, activations)

    total_variance = activations.var(dim=0).sum()
    residual_variance = (activations - recons).pow(2).mean(dim=0).sum()
    explained_variance = 1 - (residual_variance / (total_variance + 1e-10))

    l0 = (z_sparse > 0).float().sum(dim=-1).mean()
    flattened_z = z_sparse.reshape(-1, z_sparse.shape[-1])
    active_mask = (flattened_z > 0).any(dim=0)
    
    active_features = active_mask.sum()
    dead_features_pct = 100 * (1 - active_features / z_sparse.shape[-1])

    # Per-Neuron Activations for the Subject
    mean_activations = z_sparse.mean(dim=0).cpu().numpy()
    max_activations = z_sparse.max(dim=0)[0].cpu().numpy()

    # OVERLAP LOSS FIX: 
    # Overlap loss requires a batch with mixed subjects. Since evaluation 
    # is run iteratively on single subjects, the overlap loss is structurally 0.0.
    overlap_loss = 0.0
    combined_loss = mse.item() + overlap_loss

    return {
        "mse_loss": mse.item(),
        "overlap_loss": overlap_loss,
        "combined_loss": combined_loss,
        "explained_var": explained_variance.item() * 100,
        "l0_active_feats": l0.item(),
        "dead_feats_pct": dead_features_pct.item(),
        "active_mask": active_mask.cpu().numpy(),
        "mean_activations": mean_activations,
        "max_activations": max_activations
    }

def compute_functional_accuracy(model, sae, dataloader, layer, device):
    model.eval()
    sae.eval()
    transformer = model.feature
    all_original_logits = []
    all_patched_logits = []

    with torch.no_grad():
        for batch in tqdm.tqdm(dataloader, desc="Testing SAE Functional Intervention"):
            x = batch[0].to(device)

            orig_out = model(x)
            all_original_logits.append(orig_out[1].detach().cpu())

            original_fc1 = transformer.blocks[layer].mlp.fc1
            wrapper = SAEWrapper(original_fc1, sae).to(original_fc1.weight.device)
            transformer.blocks[layer].mlp.fc1 = wrapper

            try:
                patched_out = model(x)
                all_patched_logits.append(patched_out[1].detach().cpu())
            finally:
                transformer.blocks[layer].mlp.fc1 = original_fc1

    orig_logits = torch.cat(all_original_logits, dim=0)
    patch_logits = torch.cat(all_patched_logits, dim=0)

    kl_div = F.kl_div(
        F.log_softmax(patch_logits, dim=-1),
        F.softmax(orig_logits, dim=-1),
        reduction="batchmean",
    )

    orig_preds = orig_logits.argmax(dim=-1)
    patch_preds = patch_logits.argmax(dim=-1)
    agreement = (orig_preds == patch_preds).float().mean()
    diff_absolue = (orig_logits - patch_logits).abs().sum().item()

    if diff_absolue == 0:
        print("[WARNING] Zero difference detected. SAE hook may have failed.")

    return {
        "kl_divergence": kl_div.item(),
        "output_consistency_pct": agreement.item() * 100,
        "absolute_logit_diff": diff_absolue,
    }

def extract_base_activations(model, dataloader, layer, eval_samples, device):
    activations = []
    total_gathered = 0

    def capture_hook(module, input, output):
        activations.append(output.detach())

    hook_handle = model.feature.blocks[layer].mlp.fc1.register_forward_hook(capture_hook)

    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            model(x)
            total_gathered += x.shape[0] * x.shape[1] 
            if total_gathered >= eval_samples:
                break

    hook_handle.remove()
    all_act = torch.cat(activations, dim=0)
    return all_act.reshape(-1, all_act.shape[-1])[:eval_samples]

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
# EVALUATION PIPELINE
# =============================================================================
def evaluate_subject(sub_str, config, master_run_dir, processed_base, device, prefix):
    layer = config['base_model']['layer_to_extract']
    ckpt_root = Path(config['data']['checkpoints_root'])
    exp_type = config['experiment']['type']
    arch = config['sae_architecture']
    
    print(f"\nEvaluating SAE Quality for Subject {prefix}{sub_str} ({exp_type})...")

    subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"
    
    train_ds, val_ds, test_ds = get_subject_datasets(subject_dir)
    ds_map = {'train': train_ds, 'val': val_ds, 'test': test_ds}
    target_ds = ds_map[config['experiment']['dataset_type']]
    
    reference_ds = next((ds for ds in ds_map.values() if len(ds) > 0), None)
    if reference_ds is None:
        print(f"[Warning] Subject {prefix}{sub_str} has absolutely no data across all splits. Skipping.")
        return None

    sample_x = reference_ds[0][0]
    data_channels, data_time_steps = sample_x.shape

    if len(target_ds) == 0:
        print(f"[Warning] Target split '{config['experiment']['dataset_type']}' is empty for {prefix}{sub_str}. Skipping.")
        return None

    dataloader = torch.utils.data.DataLoader(target_ds, batch_size=config['base_model']['batch_size'], shuffle=False)
    
    if exp_type == 'cross-subject':
        labram_ckpt = resolve_checkpoint_path(ckpt_root, config['base_model']['source_exp_name'], "LaBraM_ecog_cross.ckpt")
    else:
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
    else:
        raise ValueError(f"Unknown SAE architecture: {arch['model_type']}")
    
    train_version = config['experiment'].get('train_version', 'v1')
    
    if exp_type == 'cross-subject':
        sae_ckpt = resolve_checkpoint_path(ckpt_root, config['sae_architecture']['source_exp_name'], f"layer{layer}_k{total_k}/sae_cross_{train_version}.pth")
    else:
        sae_ckpt = resolve_checkpoint_path(ckpt_root, config['sae_architecture']['source_exp_name'], f"layer{layer}_k{total_k}/sae_sub_{sub_str}_{train_version}.pth")

    checkpoint = torch.load(sae_ckpt, map_location=device)
    sae.load_state_dict(checkpoint.get('state_dict', checkpoint))
    if 'scale_factor' in checkpoint:
        sae.scale_factor.copy_(checkpoint['scale_factor'])
        
    sae.eval().requires_grad_(False).to(device)

    activations = extract_base_activations(model, dataloader, layer, config['experiment']['eval_samples'], device)
    completeness_metrics = compute_sae_completeness(sae, activations)
    functional_metrics = compute_functional_accuracy(model, sae, dataloader, layer, device)
    
    # Pop out the large matrices before saving
    subject_active_mask = completeness_metrics.pop("active_mask")
    subject_mean_activations = completeness_metrics.pop("mean_activations")
    subject_max_activations = completeness_metrics.pop("max_activations")
    
    combined_metrics = {
        'subject': sub_str,
        'layer': layer,
        'top_k': total_k,
        'eval_type': exp_type,
        **completeness_metrics,
        **functional_metrics
    }
    
    df = pd.DataFrame([combined_metrics])
    save_file = master_run_dir / f"eval_metrics_sub_{sub_str}.csv"
    df.to_csv(save_file, index=False)
    
    print("\n--- Results ---")
    for key, val in combined_metrics.items():
        if isinstance(val, float):
            print(f"{key}: {val:.4f}")
            
    # Return mask, mean acts, and max acts
    return subject_active_mask, subject_mean_activations, subject_max_activations

# =============================================================================
# ORCHESTRATOR 
# =============================================================================

def main():
    config = parse_dynamic_config()
    device = torch.device(config['hardware']['device'])
    
    manager = ExperimentDataManager(config)
    raw_base, processed_base, master_run_dir = manager.setup_workspace()
    
    print(f"Master Export Directory: {master_run_dir}")
    
    subjects = manager.discover_subjects(raw_base)
    manager.verify_and_prepare_data(raw_base, processed_base, subjects)
    
    prefix = manager.prefix
    
    all_subject_masks = []
    all_subject_means = []
    all_subject_maxes = []
    subject_names = []

    try:
        for subj in subjects:
            sub_str = str(subj).replace(prefix, "")
            
            result = evaluate_subject(
                sub_str=sub_str, 
                config=config, 
                master_run_dir=master_run_dir, 
                processed_base=processed_base, 
                device=device, 
                prefix=prefix
            )
            
            if result is not None:
                mask, mean_acts, max_acts = result
                all_subject_masks.append(mask)
                all_subject_means.append(mean_acts)
                all_subject_maxes.append(max_acts)
                subject_names.append(sub_str)
            
        if config['experiment']['type'] == "cross-subject" and len(all_subject_masks) > 0:
            print("\nComputing Global Subject Alignment Metrics...")
            
            mask_matrix = np.stack(all_subject_masks)
            mean_act_matrix = np.stack(all_subject_means)
            max_act_matrix = np.stack(all_subject_maxes)
            
            # Global Aggregations
            firing_counts = mask_matrix.sum(axis=0)
            global_mean_activations = mean_act_matrix.mean(axis=0)
            global_max_activations = max_act_matrix.max(axis=0)
            global_std_activations = mean_act_matrix.std(axis=0)
            
            # Contrast Score Calculation: (Subj_Mean - Global_Mean) / Global_Std
            contrast_matrix = (mean_act_matrix - global_mean_activations) / (global_std_activations + 1e-8)
            
            num_subjects = len(all_subject_masks) 
            num_total = len(firing_counts)
            
            # -------------------------------------------------------------
            # Neuron Categorization
            # -------------------------------------------------------------
            categories = np.empty(num_total, dtype=object)
            categories[firing_counts == 0] = 'dead'
            categories[firing_counts == 1] = 'specific'
            categories[(firing_counts > 1) & (firing_counts < num_subjects)] = 'noisy'
            categories[firing_counts == num_subjects] = 'universal'
            
            df_cats = pd.DataFrame({
                'neuron_id': np.arange(num_total),
                'category': categories,
                'firing_count': firing_counts,
                'global_avg_activation': global_mean_activations,
                'global_max_activation': global_max_activations
            })
            df_cats.to_csv(master_run_dir / "neuron_categories.csv", index=False)
            print(f"Saved complete neuron categorizations -> neuron_categories.csv")

            # -------------------------------------------------------------
            # Detailed Sampling (20 per group with per-subject breakdown)
            # -------------------------------------------------------------
            sampled_data = []
            np.random.seed(42) 
            
            for cat in ['universal', 'specific', 'noisy']:
                cat_indices = np.where(categories == cat)[0]
                if len(cat_indices) > 0:
                    sample_size = min(20, len(cat_indices))
                    sampled_indices = np.random.choice(cat_indices, sample_size, replace=False)
                    
                    for idx in sampled_indices:
                        row = {
                            'neuron_id': idx,
                            'category': cat,
                            'global_avg_act': global_mean_activations[idx],
                            'global_max_act': global_max_activations[idx],
                        }
                        # Add individual subject details dynamically
                        for s_idx, s_name in enumerate(subject_names):
                            row[f'Subj_{s_name}_Mean'] = mean_act_matrix[s_idx, idx]
                            row[f'Subj_{s_name}_Max'] = max_act_matrix[s_idx, idx]
                            row[f'Subj_{s_name}_Contrast'] = contrast_matrix[s_idx, idx]
                            
                        sampled_data.append(row)
            
            if sampled_data:
                df_sampled = pd.DataFrame(sampled_data)
                df_sampled.to_csv(master_run_dir / "detailed_sampled_neurons.csv", index=False)
                print(f"Saved detailed sampled neurons -> detailed_sampled_neurons.csv")

            # -------------------------------------------------------------
            # Original Global Alignment Summary Logic
            # -------------------------------------------------------------
            num_dead = np.sum(firing_counts == 0)
            num_specific = np.sum(firing_counts == 1)
            num_universal = np.sum(firing_counts == num_subjects)
            num_noisy = np.sum((firing_counts > 1) & (firing_counts < num_subjects))
            
            num_alive = num_total - num_dead
            alignment_purity = (num_specific + num_universal) / (num_alive + 1e-8)
            
            global_metrics = {
                'total_neurons': num_total,
                'alive_neurons': num_alive,
                'dead_neurons': num_dead,
                'specific_neurons': num_specific,
                'universal_neurons': num_universal,
                'noisy_neurons': num_noisy,
                'alignment_purity_score': alignment_purity * 100
            }
            
            df_global = pd.DataFrame([global_metrics])
            df_global.to_csv(master_run_dir / "global_alignment_metrics.csv", index=False)
            
            print("\n--- Global Alignment Summary ---")
            for key, val in global_metrics.items():
                if isinstance(val, float):
                    print(f"{key}: {val:.2f}")
                else:
                    print(f"{key}: {val}")

        print("\nSAE Quality Evaluation Completed Successfully.")
    finally:
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()