import os
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch
import numpy as np
from pathlib import Path

def prep_subject_data(config: dict, target_sub_id: str, raw_dir: Path, output_dir: Path):
    """
    Processes raw .pt files into Train/Val/Test sets for a specific subject.
    Automatically handles dynamic N-2-1-1 splits, ratio splits, or explicit session lists.
    """
    prefix = config['data'].get('subject_prefix', 'sub')
    sub_id_clean = str(target_sub_id).replace(prefix, "").replace("EC", "")
    
    # 1. Grab and sort all files to preserve the real-world timeline
    all_files = sorted(list(raw_dir.glob(f"sub-{int(sub_id_clean):02d}_*.pt")), key=lambda f: f.name)
    
    if not all_files:
        all_files = sorted(list(raw_dir.glob(f"{prefix}-{int(sub_id_clean):02d}_*.pt")), key=lambda f: f.name)
    
    num_files = len(all_files)
    if num_files == 0:
        raise FileNotFoundError(f"No raw .pt files found for subject {sub_id_clean} in {raw_dir}")

    train_files, val_files, test_files = [], [], []
    split_type = config['data'].get('split_type', '')

    # 2. Routing: Manual Override vs Dynamic Math vs Ratios
    if config['data'].get('train_sessions'):
        # Manual overrides take absolute precedence
        train_targets = config['data'].get('train_sessions', [])
        val_targets = config['data'].get('val_sessions', [])
        test_targets = config['data'].get('test_sessions', [])
        
        for idx, file_path in enumerate(all_files):
            session_str = f"{idx + 1:02d}"
            if session_str in train_targets: train_files.append(file_path)
            elif session_str in val_targets: val_files.append(file_path)
            elif session_str in test_targets: test_files.append(file_path)
            
    elif split_type == "N-2-1-1":
        # Dynamic Math: Train = N-2, Val = 1, Test = 1
        train_end = max(1, num_files - 2)
        val_end = max(train_end + 1, num_files - 1)
        
        train_files = all_files[:train_end]
        val_files = all_files[train_end:val_end]
        test_files = all_files[val_end:]
        
    elif 'split_ratios' in config['data']:
        ratios = config['data']['split_ratios']
        train_end = max(1, int(num_files * ratios[0]))
        val_end = max(train_end + 1, train_end + int(num_files * ratios[1]))
        
        train_files = all_files[:train_end]
        val_files = all_files[train_end:val_end]
        test_files = all_files[val_end:]

    # 3. Pooling & Shuffling Tool
    def pool_and_shuffle(file_list):
        xs, ys = [], []
        for f in file_list:
            x, y = torch.load(f, weights_only=True)
            xs.append(x.numpy())
            ys.append(y.numpy())
            
        if not xs:
            return np.array([]), np.array([])
            
        X_merged, Y_merged = np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
        idx = np.random.permutation(len(X_merged))
        return X_merged[idx], Y_merged[idx]

    # 4. Extract, Shuffle, and Save
    X_train, Y_train = pool_and_shuffle(train_files)
    X_val, Y_val = pool_and_shuffle(val_files)
    X_test, Y_test = pool_and_shuffle(test_files)

    subj_out_dir = output_dir / f"EC{int(sub_id_clean):02d}"
    subj_out_dir.mkdir(parents=True, exist_ok=True)
    
    # ALWAYS save the files, even if empty, so the orchestrator doesn't crash reading them
    np.save(subj_out_dir / "X_train.npy", X_train)
    np.save(subj_out_dir / "y_train.npy", Y_train)
    np.save(subj_out_dir / "X_val.npy", X_val)
    np.save(subj_out_dir / "y_val.npy", Y_val)
    np.save(subj_out_dir / "X_test.npy", X_test)
    np.save(subj_out_dir / "y_test.npy", Y_test)
        
    print(f"  -> Generated .npy splits for EC{int(sub_id_clean):02d}")


def get_subject_datasets(subject_dir: Path):
    """Loads standardized numpy arrays and returns PyTorch Datasets. Gracefully handles empty splits."""
    splits = {}
    for split in ['train', 'val', 'test']:
        x_path = subject_dir / f"X_{split}.npy"
        y_path = subject_dir / f"y_{split}.npy"
        
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(f"Missing data files for split '{split}' in {subject_dir}")
            
        x_np = np.load(x_path)
        y_np = np.load(y_path)
        
        # If the array is empty (e.g., no test sessions), return None instead of breaking PyTorch Lightning
        if len(x_np) == 0:
            splits[split] = None
        else:
            x = torch.tensor(x_np, dtype=torch.float32)
            y = torch.tensor(y_np, dtype=torch.long)
            splits[split] = torch.utils.data.TensorDataset(x, y)
        
    return splits['train'], splits['val'], splits['test']


def ensure_data_is_preprocessed(config: dict, raw_base: Path, processed_base: Path):
    """
    Gatekeeper function: Checks if required subjects are already formatted into .npy arrays.
    """
    exp_type = config['experiment'].get('type', 'intra-subject')
    required_subjects = []

    if exp_type == "cross-subject":
        required_subjects.extend(config['data'].get('train_subjects', []))
        required_subjects.extend(config['data'].get('val_subjects', []))
        required_subjects.extend(config['data'].get('test_subjects', []))
    else:
        required_subjects = config['data'].get('subjects', [])
        if not required_subjects and 'subject_id' in config['data']:
            required_subjects = [config['data']['subject_id']]
            
    required_subjects = list(set(required_subjects))
    missing_subjects = []
    
    for sub_id in required_subjects:
        sub_str = str(sub_id).replace("EC", "")
        target_dir = processed_base / f"EC{int(sub_str):02d}"
        
        # Check both train and test to guarantee the full generation ran
        if not (target_dir / "X_train.npy").exists() or not (target_dir / "X_test.npy").exists():
            missing_subjects.append(sub_id)
            
    if missing_subjects:
        print(f"\n[Data Integrity] Missing processed .npy files for {len(missing_subjects)} subjects.")
        print(f"Triggering automatic preprocessing from raw .pt files in {raw_base}...")
        
        for sub_id in missing_subjects:
            print(f"Processing Subject {sub_id}...")
            prep_subject_data(
                config=config, 
                target_sub_id=sub_id, 
                raw_dir=raw_base, 
                output_dir=processed_base
            )
        print("[Data Integrity] Preprocessing complete. Resuming training pipeline.\n")