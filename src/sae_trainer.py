import torch
import math
import tqdm
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import torch.nn.functional as F
import wandb

from src.data_processing.cross_loader import load_and_pool_cross_subjects
from src.data_processing.prep_linear_probe import get_subject_datasets
from src.models.labram_fine_tuned import LitEEGPTCausal
from src.models.sae import AnthropicTopK_SAE, HardRoutedPartition_SAE, calculate_masked_overlap_loss 

# =============================================================================
# SHARED UTILITIES
# =============================================================================

def load_frozen_labram(config: dict, data_channels: int, data_time_steps: int, ckpt_path: Path, device: torch.device):
    """Initializes and loads a frozen LaBraM model for feature extraction."""
    labram_base_path = config.get('base_model', {}).get('pretrained_path', './pretrained_models/labram-base.pth')
    backbone = LitEEGPTCausal.load_pretrained_model(labram_base_path, device=device)
    
    labram_model = LitEEGPTCausal(
        channels=data_channels, 
        time_steps=data_time_steps, 
        feature_model=backbone
    ) 
    
    state_dict = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    labram_model.load_state_dict(state_dict.get("state_dict", state_dict))
    labram_model.eval()
    labram_model.requires_grad_(False)
    labram_model.to(device)
    return labram_model

# =============================================================================
# CROSS-SUBJECT SAE
# =============================================================================

def prepare_cross_subject_loader(subjects, layer, config: dict, processed_base: Path, device: torch.device):
    batch_size = config['hyperparameters']['batch_size']

    train_dataset = load_and_pool_cross_subjects(subjects, 'train', processed_base)
    sample_x = train_dataset[0][0]
    data_channels, data_time_steps = sample_x.shape

    ckpt_path = resolve_checkpoint_path(config, target_filename="LaBraM_ecog_cross.ckpt")
    
    labram_model = load_frozen_labram(config, data_channels, data_time_steps, ckpt_path, device)

    activations, subject_labels = [], []

    def capture_hook(module, input, output):
        activation = output.reshape(-1, output.shape[-1]) 
        activations.append(activation.detach().cpu())

    hook_handle = labram_model.feature.blocks[layer].mlp.fc1.register_forward_hook(capture_hook)
    
    extract_batch_size = config['base_model'].get('batch_size', 128)
    train_loader = DataLoader(train_dataset, batch_size=extract_batch_size, num_workers=4, shuffle=False)

    print("Generating cross-subject activation weights...")
    with torch.no_grad():
        for batch in tqdm.tqdm(train_loader):
            x = batch[0].to(device)
            subj_id = batch[2].to(device) # batch[2] is Subject ID
            
            labram_model(x) 
            seq_len = activations[-1].shape[0] // x.shape[0]
            expanded_subj = subj_id.repeat_interleave(seq_len)
            subject_labels.append(expanded_subj.detach().cpu())
            
    hook_handle.remove() 
    all_activations = torch.cat(activations, dim=0)
    all_subject_ids = torch.cat(subject_labels, dim=0)

    # Balance subjects using WeightedRandomSampler
    unique_subjects = torch.unique(all_subject_ids)
    subject_counts = torch.tensor([(all_subject_ids == s).sum() for s in unique_subjects])
    subject_weights = 1.0 / subject_counts.float()

    sample_weights = torch.zeros_like(all_subject_ids, dtype=torch.float)
    for idx, s in enumerate(unique_subjects):
        sample_weights[all_subject_ids == s] = subject_weights[idx]

    balanced_sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    sae_dataset = TensorDataset(all_activations, all_subject_ids)
    
    sae_loader = DataLoader(
        sae_dataset, batch_size=batch_size, sampler=balanced_sampler,
        pin_memory=config['hardware'].get('pin_memory', True), 
        num_workers=config['hardware'].get('num_workers', 4)
    )

    scale_factor = 1.0 / (all_activations.std() + 1e-8)
    return sae_loader, scale_factor, all_activations

def run_cross_subject_train(subjects, layer, config: dict, processed_base: Path, master_run_dir: Path):
    device = torch.device(config['hardware']['device'])
    hparams = config['hyperparameters']
    arch = config['sae_architecture']

    sae_loader, scale_factor, all_activations = prepare_cross_subject_loader(
        subjects, layer, config, processed_base, device
    )

    _train_sae_engine(sae_loader, scale_factor, all_activations.shape[-1], layer, config, master_run_dir, device, run_suffix="cross")

# =============================================================================
# INTRA-SUBJECT SAE
# =============================================================================

def run_intra_subject_train(sub_str: str, layer: int, config: dict, processed_base: Path, master_run_dir: Path):
    device = torch.device(config['hardware']['device'])
    prefix = config['data'].get('subject_prefix', 'EC')
    subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"

    train_ds, _, _ = get_subject_datasets(subject_dir)
    sample_x = train_ds[0][0]
    data_channels, data_time_steps = sample_x.shape

    ckpt_path = resolve_checkpoint_path(config, target_filename=f"LaBraM_ecog_{sub_str}.ckpt")

    labram_model = load_frozen_labram(config, data_channels, data_time_steps, ckpt_path, device)

    activations = []
    def capture_hook(module, input, output):
        activation = output.reshape(-1, output.shape[-1]) 
        activations.append(activation.detach().cpu())

    hook_handle = labram_model.feature.blocks[layer].mlp.fc1.register_forward_hook(capture_hook)
    
    extract_batch_size = config['base_model'].get('batch_size', 128)
    train_loader = DataLoader(train_ds, batch_size=extract_batch_size, num_workers=4, shuffle=False)

    print(f"Generating activation weights for Subject {sub_str}...")
    with torch.no_grad():
        for batch in tqdm.tqdm(train_loader):
            x = batch[0].to(device)
            labram_model(x) 
            
    hook_handle.remove() 
    all_activations = torch.cat(activations, dim=0)

    # Standard dataloader for single subject (no subject IDs needed)
    sae_dataset = TensorDataset(all_activations)
    sae_loader = DataLoader(
        sae_dataset, batch_size=config['hyperparameters']['batch_size'], shuffle=True,
        pin_memory=config['hardware'].get('pin_memory', True), num_workers=config['hardware'].get('num_workers', 4)
    )

    scale_factor = 1.0 / (all_activations.std() + 1e-8)
    
    _train_sae_engine(sae_loader, scale_factor, all_activations.shape[-1], layer, config, master_run_dir, device, run_suffix=f"sub_{sub_str}")


# =============================================================================
# CORE TRAINING ENGINE
# =============================================================================

def _train_sae_engine(sae_loader, scale_factor, input_dim, layer, config, master_run_dir, device, run_suffix):
    hparams = config['hyperparameters']
    arch = config['sae_architecture']
    hidden_dim = input_dim * arch['expansion_factor']
    
    #model init
    if arch['model_type'] == "AnthropicTopK":
        sae = AnthropicTopK_SAE(
            d_in=input_dim, d_hidden=hidden_dim, scale_factor=scale_factor, 
            noise_scale=arch['noise_scale'], k=arch['top_k_final']
        ).to(device)
        total_k = arch['top_k_final']
        lambda_penalty = 0.0
    elif arch['model_type'] == "HardRoutedPartition":
        
        #weight init
        if arch['init_vector'] == "sample":
            init_weights = get_data_informed_init(sae_loader, input_dim, hidden_dim, device)
        elif arch['init_vector'] == "hypersphere":
            init_weights = get_hypersphere_init(input_dim,hidden_dim)
        else:
            init_weights = None

        sae = HardRoutedPartition_SAE(
            d_in=input_dim, d_hidden=hidden_dim, k_sub=arch['k_sub'], 
            k_univ=arch['k_univ'], num_subject_dims=arch['num_subject_dims'],
            scale_factor=scale_factor, noise_scale=arch['noise_scale'], initial_data=init_weights
        ).to(device)
        total_k = arch['k_sub'] + arch['k_univ']
        lambda_penalty = arch.get('lambda_penalty', 0.1)
    else:
        raise ValueError(f"Unknown SAE architecture: {arch['model_type']}")

    optimizer = torch.optim.Adam(sae.parameters(), lr=hparams['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    train_version = config['experiment'].get('train_version', 'v1')
    save_path = master_run_dir / f"layer{layer}_k{total_k}"
    save_path.mkdir(parents=True, exist_ok=True)
    file_path = save_path / f"sae_{run_suffix}_{train_version}.pth"

    best_loss = float('inf')
    patience_counter = 0

    sae_config = {
        "sae/d_in": input_dim, "sae/d_hidden": hidden_dim,
        "sae/k_total": total_k, "sae/scale_factor": scale_factor, 
        "sae/noise_scale": arch['noise_scale'], "sae/model_type": arch['model_type']
    }
    
    if wandb.run is None:
        wandb.init(project=config['experiment']['project'], name=f"{config['experiment']['name']}-{config['experiment']['train_version']}", config=sae_config)
    else:
        wandb.config.update(sae_config)

    for epoch in range(hparams['epochs']): 
        total_mse, total_overlap = 0.0, 0.0
        
        # Dictionary to track feature activity per subject across the epoch
        feature_active_by_subject = {}

        for batch in sae_loader:
            act = batch[0].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, z_sparse = sae(act)
            
            loss = F.mse_loss(reconstructed, act)
            total_mse += loss.item()

            if len(batch) > 1:
                subj_id = batch[1].to(device, non_blocking=True)
                
                if arch['model_type'] == "HardRoutedPartition":
                    overlap_loss = calculate_masked_overlap_loss(z_sparse, subj_id, sae.subject_mask, lambda_penalty)
                    loss += overlap_loss
                    total_overlap += overlap_loss.item()
                
                # --- Cohort Feature Activation Tracking ---
                active_mask = (z_sparse > 0)
                for s in torch.unique(subj_id):
                    s_item = s.item()
                    if s_item not in feature_active_by_subject:
                        # Initialize a boolean tracker for this subject
                        feature_active_by_subject[s_item] = torch.zeros(hidden_dim, dtype=torch.bool, device=device)
                    
                    s_mask = (subj_id == s)
                    # Use fast bitwise OR to update feature history for this subject
                    feature_active_by_subject[s_item] |= active_mask[s_mask].any(dim=0)

            # Standard batch-level tracking
            flattened_z = z_sparse.reshape(-1, z_sparse.shape[-1])
            active_features = (flattened_z > 0).any(dim=0).sum()
            dead_features_pct = 100 * (1 - active_features / hidden_dim)
            
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                sae.decoder.weight.data = F.normalize(sae.decoder.weight.data, dim=0)
                
        # --- End of Epoch Calculations ---
        avg_mse = total_mse / len(sae_loader)
        avg_overlap = total_overlap / len(sae_loader) if len(sae_loader) > 0 else 0
        combined_loss = avg_mse + avg_overlap
        
        # Process the full-epoch cohort metrics
        unique_neurons = 0
        universal_neurons = 0
        noisy_neurons = 0
        dead_neurons = 0
        subjects_without_unique = 0
        metric_str = ""
        
        if feature_active_by_subject:
            # Stack into an (S x H) matrix where S is subjects and H is hidden dims
            activation_matrix = torch.stack(list(feature_active_by_subject.values()), dim=0) 
            subjects_per_feature = activation_matrix.sum(dim=0) 
            num_subjects = activation_matrix.shape[0]

            dead_neurons = (subjects_per_feature == 0).sum().item()
            unique_neurons = (subjects_per_feature == 1).sum().item()
            universal_neurons = (subjects_per_feature == num_subjects).sum().item()
            noisy_neurons = ((subjects_per_feature > 1) & (subjects_per_feature < num_subjects)).sum().item()
            
            # Find subjects lacking private dimensions
            unique_feature_mask = (subjects_per_feature == 1)
            unique_counts_per_subject = activation_matrix[:, unique_feature_mask].sum(dim=1)
            subjects_without_unique = (unique_counts_per_subject == 0).sum().item()
            
            metric_str = (f" | Unique N: {unique_neurons} | Univ N: {universal_neurons} | "
                          f"Noisy N: {noisy_neurons} | Subs w/o Unique: {subjects_without_unique}/{num_subjects}")

        print(f"Epoch {epoch:03d} | Combined Loss: {combined_loss:.6f} | MSE: {avg_mse:.6f}{metric_str}")
        scheduler.step(combined_loss)

        if wandb.run is not None:
            log_dict = {
                "train/epoch": epoch, 
                "train/combined_loss": combined_loss, 
                "train/avg_overlap_loss": avg_overlap, 
                "train/avg_mse_loss": avg_mse, 
                "train/dead_features": dead_features_pct
            }
            if feature_active_by_subject:
                log_dict.update({
                    "metrics/dead_neurons": dead_neurons,
                    "metrics/unique_neurons": unique_neurons,
                    "metrics/universal_neurons": universal_neurons,
                    "metrics/noisy_neurons": noisy_neurons,
                    "metrics/subjects_without_unique_neurons": subjects_without_unique
                })
            wandb.log(log_dict)

        if combined_loss < best_loss:
            best_loss = combined_loss
            patience_counter = 0
            save_dict = {'state_dict': sae.state_dict(), 'scale_factor': scale_factor}
            if feature_active_by_subject:
                save_dict['subjects_per_feature'] = subjects_per_feature.cpu()
                
            torch.save(save_dict, file_path)
        else:
            patience_counter += 1
            
        if patience_counter >= hparams.get('early_stop_patience', 7):
            print(f"EARLY STOPPING at epoch {epoch}. Best Loss: {best_loss:.6f}")
            break

    if wandb.run is not None:
        wandb.finish()

def resolve_checkpoint_path(config: dict, target_filename: str) -> Path:
    """
    Locates the target checkpoint by checking for a specific run directory in the config,
    or falling back to the most recently generated timestamped directory.
    """
    ckpt_root = Path(config['data']['checkpoints_root'])
    exp_name = config['base_model']['source_exp_name']
    specific_run = config['base_model'].get('source_run_dir', None)
    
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
        
    print(f"-> Resolved Base Checkpoint: {full_path}")
    return full_path


def get_data_informed_init(sae_loader, d_in, d_hidden, device="cuda"):
    """
    Gathers real model activations from the dataloader to initialize 
    SAE encoder/decoder weights, preventing early dimensional collapse.
    """
    print(f"Generating data-informed initialization matrix ({d_hidden} x {d_in})...")
    sampled_vectors = []
    
    with torch.no_grad():
        for batch in sae_loader:
            # batch[0] is the activations tensor
            act = batch[0].to(device)
            # Flatten out batch and sequence dimensions: [B, S, D] -> [B*S, D]
            flat_act = act.reshape(-1, d_in)
            sampled_vectors.append(flat_act)
            
            # Check if we have collected enough samples
            current_count = sum(v.shape[0] for v in sampled_vectors)
            if current_count >= d_hidden:
                break
                
    # Combine and trim to exactly the size of your hidden dictionary (e.g., 3200)
    all_samples = torch.cat(sampled_vectors, dim=0)
    initial_matrix = all_samples[:d_hidden].clone()
    
    # Critical step: Unit-normalize the features along the input dimension
    initial_matrix = F.normalize(initial_matrix, dim=-1)
    
    return initial_matrix.cpu() # Return to CPU to pass cleanly into __init__

def get_hypersphere_init(d_in, d_hidden):
    """
    Generates a purely geometric initialization uniformly distributed 
    across a hypersphere. Safer than random Kaiming for Top-K.
    """
    print(f"Generating uniform hypersphere initialization matrix ({d_hidden} x {d_in})...")
    # Generate isotropic Gaussian noise
    raw_noise = torch.randn(d_hidden, d_in)
    # Project directly onto the unit sphere
    sphere_matrix = F.normalize(raw_noise, dim=-1)
    return sphere_matrix