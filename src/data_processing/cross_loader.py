import numpy as np
import torch
from pathlib import Path
from torch.utils.data import TensorDataset

def load_and_pool_cross_subjects(subject_list: list, split: str, base_dir: Path, channel_cut: int = 64):
    """
    Finds .npy folders across multiple subject IDs for a specific split
    and stacks them into a single continuous array.
    """
    pooled_x, pooled_y, pooled_ids = [], [], []

    for sub_id in subject_list:
        sub_dir = base_dir / f"EC{sub_id:02d}"
        x_path = sub_dir / f"X_{split}.npy"
        y_path = sub_dir / f"y_{split}.npy"
        
        if not x_path.exists():
            continue
            
        x = np.load(x_path)[..., :channel_cut, :]
        y = np.load(y_path)
        
        # Track Subject ID per sample to allow class balancing or group routing downstream
        sub_id_vector = np.full(shape=len(y), fill_value=sub_id, dtype=np.int64)
        
        pooled_x.append(x)
        pooled_y.append(y)
        pooled_ids.append(sub_id_vector)

    if not pooled_x:
        raise FileNotFoundError(f"No data files found for split {split} across requested subjects.")

    X_final = torch.tensor(np.concatenate(pooled_x, axis=0), dtype=torch.float32)
    Y_final = torch.tensor(np.concatenate(pooled_y, axis=0), dtype=torch.long)
    IDs_final = torch.tensor(np.concatenate(pooled_ids, axis=0), dtype=torch.long)

    return TensorDataset(X_final, Y_final, IDs_final)