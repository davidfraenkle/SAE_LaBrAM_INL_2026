import torch
import tqdm
from pathlib import Path

def get_latest_base_checkpoint(checkpoints_root: Path, exp_name: str, subject_id: str):
    """Scans the checkpoints directory to find the most recent run for the base model."""
    exp_dir = checkpoints_root / exp_name
    if not exp_dir.exists():
        raise FileNotFoundError(f"Base experiment directory not found: {exp_dir}")
        
    # Sort timestamped folders by name (which naturally sorts chronologically)
    run_folders = sorted([d for d in exp_dir.iterdir() if d.is_dir()])
    if not run_folders:
        raise FileNotFoundError(f"No runs found in {exp_dir}")
        
    latest_run = run_folders[-1]
    ckpt_path = latest_run / f"LaBraM_ecog_{subject_id}.ckpt"
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint for subject {subject_id} missing in {latest_run}")
        
    return ckpt_path

def extract_layer_activations(model, dataloader, layer_idx: int, device: torch.device):
    """Hooks into the specified layer, runs inference, and returns the concatenated CPU tensor."""
    activations = []
    
    def capture_hook(module, input, output):
        activations.append(output.detach().cpu())

    # Attach the vacuum to the specific layer
    hook_handle = model.feature.blocks[layer_idx].mlp.fc1.register_forward_hook(capture_hook)

    model.eval()
    with torch.no_grad():
        for batch in tqdm.tqdm(dataloader, desc=f"Extracting Layer {layer_idx}"):
            x = batch[0].to(device)
            model(x) 
            
    hook_handle.remove() 
    
    all_activations = torch.cat(activations, dim=0)
    return all_activations