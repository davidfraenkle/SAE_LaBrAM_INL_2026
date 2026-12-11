import os
import yaml
import torch
import numpy as np
import tqdm
from pathlib import Path
import datetime
import shutil
import shap

from utils.config_parser import parse_dynamic_config
from src.data_processing.data_manager import ExperimentDataManager
from src.utils.data import load_cross_data, get_subject_datasets
from src.utils.sae import get_latest_base_checkpoint 
from models.labram_fine_tuned import LitEEGPTCausal
from models.sae import AnthropicTopK_SAE

# IMPORTANT: Ensure this points to where your wrapper is defined
from src.utils.eval import tail_model 

# =============================================================================
# SHAPLEY CORE MATHEMATICS
# =============================================================================

def compute_shap_values(model_tail, activations, eval_samples, device):
    """
    Passes the sparse activations through the tail model using SHAP GradientExplainer.
    Uses an all-zeros tensor as the baseline background.
    """
    model_tail.eval()
    
    b, t, f = activations.shape
    
    # Cap the samples evaluated to avoid OOM, dictated by config
    activations_input = activations[:eval_samples].to(device)
    
    # Background baseline
    background_zeroes = torch.zeros((1, t, f), device=device)

    explainer = shap.GradientExplainer(model_tail, background_zeroes) 
    shap_values = explainer.shap_values(activations_input)

    return shap_values

def process_shap_metrics(shap_values, group_threshold):
    """
    Aggregates SHAP values over time and batch dimensions, sorts them by importance, 
    and groups features until the cumulative threshold is reached.
    """
    if isinstance(shap_values, list):
        # GradientExplainer sometimes returns a list of arrays (one for each class)
        shap_values = np.stack(shap_values, axis=-1)

    dims = shap_values.shape[-1]
    shap_metrics = []

    for dim in range(dims): 
        shap_by_class = shap_values[..., dim] # Shape: [batch, time, features]
        
        abs_shap = np.abs(shap_by_class)
        max_time_shap = np.max(abs_shap, axis=1) # Max over time dimension
        mean_shap = np.mean(max_time_shap, axis=0) # Mean over batch dimension

        sorted_idx = np.argsort(mean_shap)[::-1]
        sorted_scores = mean_shap[sorted_idx]
        
        # Cumulative impact array
        impact_cumulative = np.cumsum(sorted_scores) / (np.sum(sorted_scores) + 1e-8)
        
        # Find index where cumulative sum exceeds threshold
        impact_group = np.argmax(impact_cumulative >= group_threshold) + 1 
        group_idx = sorted_idx[:impact_group]

        shap_metrics.append({
            "mean_shap": mean_shap, 
            "group_idx": group_idx, 
            "impact_cumulative": impact_cumulative, 
            "sorted_idx": sorted_idx
        })

    return shap_metrics 

def extract_class_activations(model, sae, dataloader, target_class, layer, device):
    """
    Filters the dataloader for a specific class, passes data through LaBraM and SAE,
    and returns the unpooled [Batch, Time, Features] latent tensor.
    """
    all_z = []
    
    def capture_hook(module, input, output):
        with torch.no_grad():
            _, z_sparse = sae(output)
            all_z.append(z_sparse.cpu())

    hook_handle = model.feature.blocks[layer].mlp.fc1.register_forward_hook(capture_hook)

    with torch.no_grad():
        for batch in dataloader:
            x, y = batch[0], batch[1]
            
            # Mask data to only process the specific task/class
            mask = (y == target_class)
            if not mask.any():
                continue
                
            x_masked = x[mask].to(device)
            model(x_masked)

    hook_handle.remove()
    
    if len(all_z) == 0:
        return None
        
    sparse_z = torch.cat(all_z, dim=0)
    return sparse_z

# =============================================================================
# EXPERIMENT PIPELINES
# =============================================================================

def execute_shap_extraction(sub_str, model, sae, dataloader, unique_classes, config, master_run_dir, device, prefix):
    """Core loop executing SHAP calculations per class dimension."""
    layer = config['base_model']['layer_to_extract']
    eval_samples = config['experiment']['eval_samples']
    group_threshold = config['experiment']['group_threshold']
    
    print(f"Calculating SHAP values for Subject {prefix}{sub_str} across {len(unique_classes)} dimensions...")
    
    # Initialize the prediction tail wrapper
    steering_tail = tail_model(sae_model=sae, original_model=model).to(device)
    
    for d in unique_classes:
        # Extract 3D latent tensor [Batch, Time, Features]
        dim_z = extract_class_activations(model, sae, dataloader, d, layer, device)
        if dim_z is None:
            print(f"Skipping dim {d} - no samples found.")
            continue
        
        # Calculate Explainer SHAP values
        shap_values = compute_shap_values(steering_tail, dim_z, eval_samples, device)
        
        # Aggregate and Sort Metrics
        shap_metrics = process_shap_metrics(shap_values, group_threshold)
        
        # Save Outputs Per Prediction Class
        for pred, metrics in enumerate(shap_metrics):
            save_payload = {
                'mean_shap': metrics["mean_shap"],
                'impact_cumulative': metrics["impact_cumulative"], 
                'sorted_idx': metrics["sorted_idx"],
                f"top_group_idx_{d}{pred}": metrics["group_idx"],
                f"top_group_impact_{d}{pred}": np.sum(metrics["mean_shap"][metrics["group_idx"]]),
                f"group_length_{d}{pred}": len(metrics["group_idx"])
            }
            
            save_path = master_run_dir / f"subject_{sub_str}_dim{d}_pred{pred}.npy"
            np.save(file=save_path, arr=save_payload)

def run_cross_subject_pipeline(config, master_run_dir, subjects, processed_base, device, prefix):
    """Executes SHAP evaluations using the shared cross-subject SAE."""
    layer = config['base_model']['layer_to_extract']
    k_sae = config['sae_architecture']['top_k_final']
    ckpt_root = Path(config['data']['checkpoints_root'])
    
    # Dynamically grab dimensions from the first subject's dataset
    first_sub_str = str(subjects[0]).replace(prefix, "")
    sample_dir = processed_base / f"{prefix}{int(first_sub_str):02d}"
    sample_ds, _, _ = get_subject_datasets(sample_dir)
    data_channels, data_time_steps = sample_ds[0][0].shape

    # Load Models
    labram_ckpt = ckpt_root / config['base_model']['source_exp_name'] / "LaBraM_ecog_cross.ckpt"
    model = LitEEGPTCausal(channels=data_channels, time_steps=data_time_steps) 
    model.load_state_dict(torch.load(labram_ckpt, map_location=device).get("state_dict", torch.load(labram_ckpt, map_location=device)))
    model.eval().requires_grad_(False).to(device)
    
    input_dim = model.feature.blocks[layer].mlp.fc1.out_features
    hidden_dim = input_dim * config['sae_architecture']['expansion_factor']
    
    sae_ckpt = ckpt_root / config['sae_architecture']['source_exp_name'] / f"layer{layer}_k{k_sae}" / "cross-subject_v1.pth"
    sae = AnthropicTopK_SAE(d_in=input_dim, d_hidden=hidden_dim, k=k_sae)
    sae.load_state_dict(torch.load(sae_ckpt, map_location=device).get('state_dict', torch.load(sae_ckpt, map_location=device)))
    sae.eval().requires_grad_(False).to(device)

    for subj in subjects:
        sub_str = str(subj).replace(prefix, "")
        print(f"\n--- Processing Cross-Subject SHAP for {prefix}{sub_str} ---")
        
        subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"
        train_ds, val_ds, test_ds = get_subject_datasets(subject_dir)
        
        ds_map = {'train': train_ds, 'val': val_ds, 'test': test_ds}
        target_ds = ds_map[config['experiment']['dataset_type']]
        dataloader = torch.utils.data.DataLoader(target_ds, batch_size=config['base_model']['batch_size'], shuffle=False)
        
        # Discover unique classes
        all_y = [batch[1] for batch in dataloader]
        unique_classes = torch.cat(all_y).unique().cpu().numpy()
        
        execute_shap_extraction(sub_str, model, sae, dataloader, unique_classes, config, master_run_dir, device, prefix)


def run_intra_subject_pipeline(config, master_run_dir, subjects, processed_base, device, prefix):
    """Executes SHAP evaluations using individual intra-subject SAEs."""
    layer = config['base_model']['layer_to_extract']
    k_sae = config['sae_architecture']['top_k_final']
    ckpt_root = Path(config['data']['checkpoints_root'])

    for subj in subjects:
        sub_str = str(subj).replace(prefix, "")
        print(f"\n--- Processing Intra-Subject SHAP for {prefix}{sub_str} ---")
        
        subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"
        train_ds, val_ds, test_ds = get_subject_datasets(subject_dir)
        
        ds_map = {'train': train_ds, 'val': val_ds, 'test': test_ds}
        target_ds = ds_map[config['experiment']['dataset_type']]
        dataloader = torch.utils.data.DataLoader(target_ds, batch_size=config['base_model']['batch_size'], shuffle=False)
        
        sample_x, _ = target_ds[0]
        data_channels, data_time_steps = sample_x.shape
        
        # Load subject-specific models
        labram_ckpt = get_latest_base_checkpoint(ckpt_root, config['base_model']['source_exp_name'], sub_str)
        model = LitEEGPTCausal(channels=data_channels, time_steps=data_time_steps)
        model.load_state_dict(torch.load(labram_ckpt, map_location=device))
        model.eval().requires_grad_(False).to(device)
        
        input_dim = model.feature.blocks[layer].mlp.fc1.out_features
        hidden_dim = input_dim * config['sae_architecture']['expansion_factor']
        
        sae_ckpt = ckpt_root / config['sae_architecture']['source_exp_name'] / f"layer{layer}_k{k_sae}" / f"sae_layer{layer}_sub_{sub_str}.pth"
        sae = AnthropicTopK_SAE(d_in=input_dim, d_hidden=hidden_dim, k=k_sae)
        sae.load_state_dict(torch.load(sae_ckpt, map_location=device).get('state_dict', torch.load(sae_ckpt, map_location=device)))
        sae.eval().requires_grad_(False).to(device)

        unique_classes = torch.cat([batch[1] for batch in dataloader]).unique().cpu().numpy()
        execute_shap_extraction(sub_str, model, sae, dataloader, unique_classes, config, master_run_dir, device, prefix)

# =============================================================================
# ORCHESTRATOR
# =============================================================================

def main():
    # 1. Dynamic Config Initialization
    config = parse_dynamic_config()
    device = torch.device(config['hardware']['device'])
    
    # 2. Data Manager Setup
    manager = ExperimentDataManager(config)
    raw_base, processed_base, _ = manager.setup_workspace()
    
    # 3. Redirect Output Specifically for SHAP Metrics
    layer = config['base_model']['layer_to_extract']
    k_sae = config['sae_architecture']['top_k_final']
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = config['experiment']['name']
    
    master_run_dir = Path(config['data'].get('checkpoints_root', "./checkpoints")) / exp_name / f"layer{layer}_k{k_sae}_{timestamp}"
    master_run_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Master Export Directory: {master_run_dir}")

    # 4. Gatekeeper Verification
    subjects = manager.discover_subjects(raw_base)
    manager.verify_and_prepare_data(raw_base, processed_base, subjects)
    
    prefix = manager.prefix

    # 5. Route Execution
    try:
        if config['experiment']['type'] == "cross-subject":
            run_cross_subject_pipeline(config, master_run_dir, subjects, processed_base, device, prefix)
        elif config['experiment']['type'] == "intra-subject":
            run_intra_subject_pipeline(config, master_run_dir, subjects, processed_base, device, prefix)
        else:
            raise ValueError(f"Unknown experiment type: {config['experiment']['type']}")
        
        print("\nSHAP Extraction Completed Successfully.")
    finally:
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()