import pandas as pd
from pathlib import Path
import shutil
import matplotlib.pyplot as plt
import seaborn as sns

def load_eval_metrics(master_run_dir: str | Path) -> pd.DataFrame:
    """Aggregates all subject-specific evaluation metrics into a single DataFrame."""
    target_dir = Path(master_run_dir)
    csv_files = list(target_dir.glob("eval_metrics_sub_*.csv"))
    
    if not csv_files:
        print(f"[Warning] No evaluation CSVs found in {target_dir}")
        return pd.DataFrame()
        
    df_list = [pd.read_csv(f) for f in csv_files]
    master_df = pd.concat(df_list, ignore_index=True)
    
    # Sort logically by subject
    if 'subject' in master_df.columns:
        master_df = master_df.sort_values(by='subject').reset_index(drop=True)
        
    return master_df

def load_steering_metrics(master_run_dir: str | Path) -> pd.DataFrame:
    """Aggregates all subject-specific steering metrics into a single DataFrame."""
    target_dir = Path(master_run_dir)
    csv_files = list(target_dir.glob("steering_metrics_sub_*.csv"))
    
    if not csv_files:
        print(f"[Warning] No steering CSVs found in {target_dir}")
        return pd.DataFrame()
        
    df_list = [pd.read_csv(f) for f in csv_files]
    master_df = pd.concat(df_list, ignore_index=True)
    
    if 'subject' in master_df.columns and 'alpha' in master_df.columns:
        master_df = master_df.sort_values(by=['subject', 'alpha']).reset_index(drop=True)
        
    return master_df

def load_global_alignment(master_run_dir: str | Path) -> pd.DataFrame:
    """Loads the cross-subject global alignment summary."""
    target_path = Path(master_run_dir) / "global_alignment_metrics.csv"
    if not target_path.exists():
        print(f"[Warning] Global alignment metrics not found at {target_path}")
        return pd.DataFrame()
        
    return pd.read_csv(target_path)

def prepare_for_download(master_run_dir: str | Path, output_name: str = "export_archive"):
    """
    Zips the CSVs and essential configs (ignoring heavy .pt/.npz files) 
    to make downloading from containers faster. Supports absolute output target paths.
    """
    target_dir = Path(master_run_dir)
    out_path = Path(output_name)
    
    # 1. Determine safe temporary and destination paths
    if out_path.is_absolute():
        # Ensure the destination folder (e.g., /media) exists
        out_path.parent.mkdir(parents=True, exist_ok=True)
        archive_dest = out_path
        export_dir = out_path.parent / f"{out_path.name}_temp"
    else:
        archive_dest = target_dir.parent / out_path
        export_dir = target_dir.parent / f"{out_path.name}_temp"
        
    export_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 2. Copy only lightweight metrics and configuration data
        copied_any = False
        for file in target_dir.glob("*.csv"):
            shutil.copy(file, export_dir)
            copied_any = True
        for file in target_dir.glob("*.yaml"):
            shutil.copy(file, export_dir)
            copied_any = True
            
        if not copied_any:
            print(f"[Warning] No analytical CSV or YAML files discovered in {target_dir}")

        # 3. Zip it up (shutil automatically appends '.zip')
        shutil.make_archive(str(archive_dest), 'zip', export_dir)
        print(f"Archive ready for download: {archive_dest}.zip")
        
    finally:
        # 4. Clean up temp extraction space safely
        if export_dir.exists():
            shutil.rmtree(export_dir)

import os
from pathlib import Path
import pandas as pd

def find_latest_run(exp_root: str | Path, pattern: str = "*") -> Path:
    """
    Finds the most recently created directory within an experiment folder.
    e.g., ./checkpoints/Steering_Sweep_Corr_HardRouted/triplet_corr_mode_a_layer11_k32_...
    """
    root = Path(exp_root)
    # Find all subdirs matching the pattern, sort by mtime (modified time)
    runs = sorted([d for d in root.glob(pattern) if d.is_dir()], key=os.path.getmtime)
    
    if not runs:
        raise FileNotFoundError(f"No runs found in {exp_root}")
    
    print(f"Loading latest run: {runs[-1].name}")
    return runs[-1]