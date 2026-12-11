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
# =============================================================================

import torch
from src.utils.config_parser import parse_dynamic_config
from src.data_processing.data_manager import ExperimentDataManager
from src.labram_trainer import train_labram_model # <-- UPDATED IMPORT
from src.data_processing.cross_loader import load_and_pool_cross_subjects
from src.data_processing.prep_linear_probe import get_subject_datasets

def main():
    config = parse_dynamic_config()
    exp_type = config['experiment'].get('type', 'intra-subject')
    
    manager = ExperimentDataManager(config)
    raw_base, processed_base, master_run_dir = manager.setup_workspace()
    
    print(f"Starting {exp_type.upper()} LaBraM Fine-Tuning Pipeline...")
    print(f"Master Run Directory: {master_run_dir}")

    subjects = manager.discover_subjects(raw_base)
    manager.verify_and_prepare_data(raw_base, processed_base, subjects)

    if exp_type == "cross-subject":
        print("Pooling subjects into unified matrices...")
        train_ds = load_and_pool_cross_subjects(config['data']['train_subjects'], 'train', processed_base)
        val_ds = load_and_pool_cross_subjects(config['data']['val_subjects'], 'val', processed_base)
        
        # Call the renamed fine-tuning function
        train_labram_model(
            train_ds=train_ds, 
            valid_ds=val_ds, 
            config=config, 
            run_name=f"{config['experiment']['name']}_cross_subject", 
            save_path=master_run_dir / "LaBraM_ecog_cross.ckpt", 
            verbose=True
        )

    elif exp_type in ["intra-subject", "cross-session"]:
        print(f"Found {len(subjects)} subjects. Commencing sequential training loop...")
        prefix = manager.prefix

        for sub_id in subjects:
            sub_str = str(sub_id).replace(prefix, "")
            print(f"\n=== Processing Subject {prefix}{sub_str} ===")
            
            subject_dir = processed_base / f"{prefix}{int(sub_str):02d}"
            
            try:
                train_ds, val_ds, _ = get_subject_datasets(subject_dir)
                train_labram_model(
                    train_ds=train_ds, 
                    valid_ds=val_ds, 
                    config=config, 
                    run_name=f"{config['experiment']['name']}_sub_{sub_str}", 
                    save_path=master_run_dir / f"LaBraM_ecog_{sub_str}.ckpt", 
                    verbose=True
                )
            except Exception as e:
                print(f"Failed on subject {sub_id}: {e}")
    else:
        raise ValueError(f"Unknown experiment type: {exp_type}")

if __name__ == "__main__":
    main()