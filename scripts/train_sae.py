import torch
import os
from pathlib import Path

# =============================================================================
# ULTIMATE HPC CONTAINER PATCH
# =============================================================================
_cache_dir = os.path.abspath("./.local_cache")
Path(_cache_dir).mkdir(parents=True, exist_ok=True)
os.environ["HOME"] = _cache_dir
os.environ["XDG_CACHE_HOME"] = _cache_dir
os.environ["XDG_CONFIG_HOME"] = _cache_dir
os.environ["WANDB_DIR"] = _cache_dir
os.environ["HF_HOME"] = _cache_dir
# =============================================================================

from src.utils.config_parser import parse_dynamic_config
from src.data_processing.data_manager import ExperimentDataManager
from src.sae_trainer import run_cross_subject_train, run_intra_subject_train

def main():
    config = parse_dynamic_config()
    exp_type = config['experiment'].get('type', 'intra-subject')
    layer = config['base_model']['layer_to_extract']
    
    # 1. Initialize Global Data Manager
    manager = ExperimentDataManager(config)
    raw_base, processed_base, master_run_dir = manager.setup_workspace()
    
    print(f"Starting {exp_type.upper()} SAE Pipeline.")
    print(f"Master Run Directory: {master_run_dir}")

    # 2. Gatekeeper Verification
    subjects = manager.discover_subjects(raw_base)
    manager.verify_and_prepare_data(raw_base, processed_base, subjects)

    # 3. Execution Routing
    try:
        if exp_type == "cross-subject":
            run_cross_subject_train(
                subjects=subjects, 
                layer=layer, 
                config=config, 
                processed_base=processed_base, 
                master_run_dir=master_run_dir
            )
            print("\nCross-Subject SAE training completed successfully.")

        elif exp_type in ["intra-subject", "cross-session"]:
            print(f"Found {len(subjects)} subjects. Commencing sequential SAE extraction...")
            prefix = manager.prefix

            for sub_id in subjects:
                sub_str = str(sub_id).replace(prefix, "")
                print(f"\n=== Processing Subject {prefix}{sub_str} ===")
                
                run_intra_subject_train(
                    sub_str=sub_str,
                    layer=layer,
                    config=config,
                    processed_base=processed_base,
                    master_run_dir=master_run_dir
                )
            print("\nIntra-Subject SAE training completed successfully.")
            
        else:
            raise ValueError(f"Unknown experiment type: {exp_type}")

    except Exception as e:
        print(f"\nPipeline failed during execution: {e}")
        raise e
    finally:
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()