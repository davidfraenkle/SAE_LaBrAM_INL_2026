import yaml
import datetime
from pathlib import Path

from src.data_processing.prep_linear_probe import prep_subject_data

class ExperimentDataManager:
    """
    Centralized controller for workspace initialization, subject discovery, 
    and automatic Two-Tier data verification (Download -> Preprocess).
    """
    def __init__(self, config: dict):
        self.config = config
        self.dataset_name = config['data']['dataset_name']
        self.exp_type = config['experiment'].get('type', 'intra-subject')
        self.exp_name = config['experiment']['name']
        self.prefix = config['data'].get('subject_prefix', 'EC')
        
        # Safely extract split_type (defaults to 'default_split' if not found in older configs)
        self.split_type = config['data'].get('split_type', 'default_split')

    def setup_workspace(self):
        """Builds paths, creates the master run directory, and saves the config snapshot."""
        raw_base = Path("./data/raw") / self.dataset_name
        
        # --- VERSIONED DATA CACHE ---
        # Instead of generic "/AJILE12", this creates "/AJILE12_N-2-1-1" 
        # protecting your older datasets from being overwritten or misread.
        processed_dir_name = f"{self.dataset_name}_{self.split_type}"
        processed_base = Path("./data/processed") / processed_dir_name
        # ----------------------------
        
        original_ckpt_root = Path(self.config['data'].get('checkpoints_root', "./checkpoints"))

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        master_run_dir = original_ckpt_root / self.exp_name / f"{self.exp_name}_{timestamp}"
        
        # Ensure all required directories exist
        master_run_dir.mkdir(parents=True, exist_ok=True)
        raw_base.mkdir(parents=True, exist_ok=True)
        processed_base.mkdir(parents=True, exist_ok=True)

        with open(master_run_dir / "config_run_snapshot.yaml", "w") as f:
            yaml.dump(self.config, f)

        return raw_base, processed_base, master_run_dir

    def discover_subjects(self, raw_base: Path):
        """Resolves the subject list dynamically from config or by scanning the raw folder."""
        subjects = []
        
        # 1. Config Routing: Check cross-subject matrices first
        if self.exp_type == "cross-subject":
            subjects.extend(self.config['data'].get('train_subjects', []))
            subjects.extend(self.config['data'].get('val_subjects', []))
            subjects.extend(self.config['data'].get('test_subjects', []))
            
        # 2. Config Routing: Check standard intra-subject arrays
        if not subjects:
            subjects.extend(self.config['data'].get('subjects', []))
            
        if not subjects and 'subject_id' in self.config['data']:
            subjects.append(self.config['data']['subject_id'])
             
        # Deduplicate while preserving order
        subjects = list(dict.fromkeys(subjects))

        # 3. Auto-Discovery Fallback: Scan flat .pt files if config lists are entirely empty
        if not subjects and raw_base.exists():
            discovered = set()
            # Scan flat files (e.g., 'sub-01_7a8fe889.pt') and extract the digits
            for f in raw_base.glob("*.pt"):
                prefix_part = f.name.split('_')[0] # isolates 'sub-01' or 'EC01'
                digits = ''.join(filter(str.isdigit, prefix_part)) # extracts '01'
                if digits:
                    discovered.add(int(digits))
            subjects = sorted(list(discovered))
            
        if not subjects:
            raise ValueError(
                "No subjects found in config and no raw files exist locally. "
                "To trigger an automatic download, you must explicitly list the targeted subjects in your config file."
            )
            
        return subjects

    def verify_and_prepare_data(self, raw_base: Path, processed_base: Path, required_subjects: list):
        """
        Two-Tier Gatekeeper: 
        1. Checks if .npy files exist.
        2. If missing, checks if raw .pt files exist.
        3. Downloads missing .pt files from DANDI.
        4. Preprocesses .pt files into .npy arrays.
        """
        # Ensure list is unique
        required_subjects = list(set(required_subjects))
        
        missing_processed = []
        missing_raw = []

        # Tier 1 & 2 Checks
        for sub_id in required_subjects:
            sub_str = str(sub_id).replace(self.prefix, "").replace("EC", "")
            target_processed_dir = processed_base / f"{self.prefix}{int(sub_str):02d}"

            if not (target_processed_dir / "X_train.npy").exists():
                missing_processed.append(sub_id)
                
                # --- FIX: ALWAYS CHECK FOR BIDS STANDARD "sub-" FIRST ---
                raw_files = list(raw_base.glob(f"sub-{int(sub_str):02d}_*.pt"))
                
                # Fallback if you happened to manually rename them to match your config
                if not raw_files:
                    raw_files = list(raw_base.glob(f"{self.prefix}-{int(sub_str):02d}_*.pt"))
                
                if not raw_files:
                    missing_raw.append(sub_id)

        # Tier 1 Action: Download from DANDI
        if missing_raw:
            print(f"\n[Data Manager] Missing RAW DANDI files for {len(missing_raw)} subjects.")
            print(f"Triggering automatic cloud extraction to {raw_base}...")

            from src.data_processing.dandi_load import download_subject_data 

            for sub_id in missing_raw:
                sub_str = str(sub_id).replace(self.prefix, "").replace("EC", "")
                print(f" -> Downloading Subject {sub_str} from DANDI...")
                
                download_subject_data(
                    subject_id=f"{int(sub_str):02d}", 
                    output_dir=str(raw_base)
                )
            print("[Data Manager] Cloud extraction complete.\n")

        # Tier 2 Action: Preprocess to .npy matrices
        if missing_processed:
            print(f"\n[Data Manager] Missing processed .npy matrices for {len(missing_processed)} subjects.")
            print(f"Triggering automatic chronological preprocessing...")

            for sub_id in missing_processed:
                sub_str = str(sub_id).replace(self.prefix, "").replace("EC", "")
                print(f" -> Processing Subject {sub_str}...")
                
                prep_subject_data(
                    config=self.config,
                    target_sub_id=sub_id,
                    raw_dir=raw_base,
                    output_dir=processed_base
                )
            print("[Data Manager] Preprocessing complete. Resuming pipeline.\n")