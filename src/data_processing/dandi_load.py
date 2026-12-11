import os

# --- PATCH FOR CONTAINER ENVIRONMENTS ---
# Force all cache directories into the local writable workspace
# BEFORE importing pynwb or any platformdirs dependents.
os.environ["XDG_CACHE_HOME"] = os.path.abspath("./.cache")
os.environ["XDG_CONFIG_HOME"] = os.path.abspath("./.config")
# ----------------------------------------

import torch
import numpy as np
import pynwb
import lindi
from dandi.dandiapi import DandiAPIClient
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import shutil

# Parameters matching your LitEEGPTCausal setup
WINDOW_SECONDS = 2  
SAMPLE_RATE = 500   
CHANNELS = 64       

def process_single_asset(args):
    """Worker task that handles a single NWB asset in an isolated process."""
    sub_id, asset_path, asset_identifier, asset_size, output_dir, cache_base_dir = args
    
    # Create an isolated cache directory unique to THIS specific file/process
    unique_cache_dir = os.path.join(cache_base_dir, f"{sub_id}_{asset_identifier[:8]}")
    os.makedirs(unique_cache_dir, exist_ok=True)
    
    local_cache = lindi.LocalCache(cache_dir=unique_cache_dir)
    lindi_url = f"https://lindi.neurosift.org/dandi/dandisets/000055/assets/{asset_identifier}/nwb.lindi.json"
    
    try:
        f = lindi.LindiH5pyFile.from_lindi_file(lindi_url, local_cache=local_cache)
        with pynwb.NWBHDF5IO(file=f, mode='r') as io:
            nwb = io.read()
            
            # 1. Behavior Extraction
            behavior_mod = nwb.processing["behavior"]
            if "ReachEvents" in behavior_mod.data_interfaces:
                reach_timestamps = behavior_mod.data_interfaces["ReachEvents"].timestamps[:]
            else:
                reach_timestamps = behavior_mod["ReachEvents"].timestamps[:]
                
            # 2. Acquisition Extraction
            ecog_data = None
            for obj in nwb.acquisition.values():
                if hasattr(obj, 'data') and len(obj.data.shape) >= 2 and obj.data.shape[1] >= CHANNELS:
                    ecog_data = obj.data
                    break
        
        if ecog_data is None:
            # Clean up cache on skip to save disk space
            shutil.rmtree(unique_cache_dir, ignore_errors=True)
            return f"[Skip] No valid ECoG in {asset_identifier[:8]}"

        X_list = []
        Y_list = []
        
        window_frames = int(WINDOW_SECONDS * SAMPLE_RATE)
        half_window = window_frames // 2
        max_idx = ecog_data.shape[0] - window_frames
        
        # 3. Fast Sequential Extraction of Reach Windows
        for ts in reach_timestamps:
            center_idx = int(ts * SAMPLE_RATE)
            start_idx = center_idx - half_window
            end_idx = center_idx + half_window
            
            if start_idx >= 0 and end_idx < ecog_data.shape[0]:
                chunk = ecog_data[start_idx:end_idx, :CHANNELS] 
                X_list.append(chunk.T)
                Y_list.append(1.0)
        
        # 4. Fast Sequential Extraction of Rest Windows
        num_negatives = len(X_list) 
        rand_indices = np.random.randint(half_window, max_idx, size=num_negatives)
        rand_indices.sort()  
        
        for idx in rand_indices:
            chunk = ecog_data[idx - half_window:idx + half_window, :CHANNELS]
            X_list.append(chunk.T)
            Y_list.append(0.0)
                    
        # 5. Compile and Save
        if len(X_list) > 0:
            X_tensor = torch.tensor(np.stack(X_list), dtype=torch.float32)
            Y_tensor = torch.tensor(np.array(Y_list), dtype=torch.long)
            
            save_path = os.path.join(output_dir, f"{sub_id}_{asset_identifier[:8]}.pt")
            torch.save((X_tensor, Y_tensor), save_path)
            
            # Clean up the cache folder after a successful save to preserve storage space
            shutil.rmtree(unique_cache_dir, ignore_errors=True)
            return f"Saved {sub_id} block ({X_tensor.shape[0]} samples)"
            
    except Exception as e:
        shutil.rmtree(unique_cache_dir, ignore_errors=True)
        return f"Error on {asset_identifier[:8]}: {e}"
        
    shutil.rmtree(unique_cache_dir, ignore_errors=True)
    return f"No samples for {asset_identifier[:8]}"

def download_subject_data(subject_id: str, output_dir: str):
    """
    Connects to the DANDI archive, isolates a specific subject's NWB assets, 
    and downloads/slices them using a multiprocessing pool.
    
    Args:
        subject_id (str): The zero-padded subject identifier (e.g., "01", "12").
        output_dir (str): The root directory where raw .pt files should be stored.
    """
    os.makedirs(output_dir, exist_ok=True)
    cache_base_dir = os.path.join(output_dir, "_dandi_cache")
    os.makedirs(cache_base_dir, exist_ok=True)
    
    # Format to DANDI spec
    sub_prefix = f"sub-{subject_id}"
    print(f"Connecting to DANDI Archive for {sub_prefix}...")
    
    tasks = []
    
    with DandiAPIClient() as client:
        dandiset = client.get_dandiset("000055", "draft")
        
        # Grab only the target subject's directory prefix
        assets = list(dandiset.get_assets_with_path_prefix(f"{sub_prefix}/"))
        assets.sort(key=lambda a: a.path)
        
        for asset in assets:
            if asset.path.endswith(".nwb"):
                tasks.append((
                    sub_prefix, 
                    asset.path, 
                    asset.identifier, 
                    asset.size,
                    output_dir,
                    cache_base_dir
                ))
                    
    print(f"Found {len(tasks)} NWB assets for {sub_prefix}.")
    
    if not tasks:
        print(f"[Warning] No assets found matching prefix '{sub_prefix}/' in Dandiset 000055.")
        return

    num_workers = min(cpu_count(), 6)
    print(f"Spawning Parallel Pool with {num_workers} workers...")
    
    # Execute the threaded downloads
    with Pool(processes=num_workers) as pool:
        results = pool.imap_unordered(process_single_asset, tasks)
        
        for msg in tqdm(results, total=len(tasks), desc=f"Extracting {sub_prefix}", unit="file"):
            if msg:
                tqdm.write(f"  {msg}")
                
    # Final cleanup of the base cache directory structure
    try:
        shutil.rmtree(cache_base_dir, ignore_errors=True)
    except:
        pass

# =============================================================================
# STANDALONE EXECUTION
# =============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Standalone DANDI Downloader for AJILE12")
    parser.add_argument("--subject", type=str, required=True, help="Subject ID to download (e.g., '01')")
    parser.add_argument("--out", type=str, default="./data/raw/AJILE12", help="Output directory")
    args = parser.parse_args()
    
    download_subject_data(subject_id=args.subject, output_dir=args.out)