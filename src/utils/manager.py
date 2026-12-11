from pathlib import Path

class ExperimentFileSystem:
    """Manages absolute and relative infrastructure topology dynamically."""
    def __init__(self, base_data_dir="./data", base_output_dir="./artifacts"):
        self.data_root = Path(base_data_dir).resolve()
        self.output_root = Path(base_output_dir).resolve()

    def get_dataset_path(self, data_set: str) -> Path:
        path = self.data_root / str(data_set)
        if not path.exists():
            raise ValueError(f"Data directory {path} not found.")
        return path

    def get_model_checkpoint(self, train_type: str, subject_id: str = None) -> Path:
        ckpt_dir = self.data_root / "LaBraM_base_200_AJILE12" / ".checkpoints"
        if train_type in ['cross-subject', 'monosem-cross-subject']:
            return ckpt_dir / "LaBraM_ecog_cross.ckpt"
        elif train_type == 'intra-subject':
            if subject_id is None:
                raise ValueError("subject_id required for intra-subject mapping.")
            return ckpt_dir / f"LaBraM_ecog_{subject_id}.ckpt"
        raise ValueError(f"Unknown training type: {train_type}")

    def get_sae_checkpoint(self, train_type: str, layer: int, k: int, sae_name: str = None, subject_id: str = None) -> Path:
        if train_type == 'cross-subject':
            return self.output_root / "checkpoints" / f"labram_sae_layer_{layer}" / f"k{k}" / f"sae_cross-{sae_name}.pth"
        elif train_type == 'monosem-cross-subject':
            return self.output_root / "checkpoints" / "monosem_cross_subject" / f"layer{layer}_k{k}" / f"{train_type}_{sae_name}.pth"
        elif train_type == 'intra-subject':
            return self.output_root / "checkpoints" / f"labram_sae_layer_{layer}" / f"k{k}" / f"sae_subject_{subject_id}.pth"
        raise ValueError(f"Unknown target training type: {train_type}")

    def get_shapley_output_dir(self, layer: int, k_sae: int, run_id: str = "default") -> Path:
        path = self.output_root / "shapley_runs" / run_id / f"layer{layer}_k{k_sae}"
        path.mkdir(parents=True, exist_ok=True)
        return path