from pathlib import Path
import torch
import numpy as np

def get_subject_datasets(subject_dir: Path):
    """
    Modular loader: Finds numpy arrays in a given folder and returns PyTorch Datasets.
    """
    splits = {}
    for split in ['train', 'val', 'test']:
        x_path = subject_dir / f"X_{split}.npy"
        y_path = subject_dir / f"y_{split}.npy"
        
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(f"Missing data files for split '{split}' in {subject_dir}")
            
        x = torch.tensor(np.load(x_path), dtype=torch.float32)
        y = torch.tensor(np.load(y_path), dtype=torch.long)
        splits[split] = torch.utils.data.TensorDataset(x, y)
        
    return splits['train'], splits['val'], splits['test']