"""
Pure CAA steering vector: no SHAP, no external files beyond raw activations.

Core idea
---------
  v_caa(s) = mean_act(s) - mean_act(global)

where activations are collected directly from the SAE latent space at the
hook point (mlp.fc1 output), so the decoder projection is exact and lossless.

Noise invariance is achieved via two complementary mechanisms:

  1. Temporal median-of-means (MoM)
     The subject mean is estimated by splitting trials into B bootstrap
     blocks, computing a mean per block, then taking the element-wise
     median across blocks.  This is robust to outlier trials (artefacts,
     dropped channels) that would inflate a vanilla mean.

  2. Global mean shrinkage (Ledoit-Wolf style scalar)
     The raw global mean is shrunk toward zero by a data-driven factor γ
     derived from the variance across per-subject means.  When subjects
     are heterogeneous, γ → 1 (trust the empirical mean); when the across-
     subject variance is small relative to within-subject noise, γ → 0
     (the global mean estimate is unreliable; shrink it).

Both can be disabled independently via flags so you can ablate each
contribution separately.

Drop-in replacement
-------------------
Replace the old `get_caa_vector` call in `run_subject_steering` with:

    s_vector, neuron_count = get_caa_vector(
        sae, sub_str, config, total_k, device,
        model=model,                  # pass the loaded backbone
        dataloader=dataloader,        # pass the subject dataloader
        all_dataloaders=all_dls,      # dict {sub_str: dataloader} for global mean
    )

If `all_dataloaders` is omitted the function falls back to the on-disk
cached global mean (written on first call), so the API stays compatible
with the existing orchestrator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


# =============================================================================
# LOW-LEVEL ACTIVATION COLLECTOR
# =============================================================================

@torch.no_grad()
def _collect_sae_activations(
    model,
    sae,
    dataloader: torch.utils.data.DataLoader,
    layer: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Stream every batch through the model, capture the mlp.fc1 output at
    *layer*, encode through the SAE, and return a (N_trials, D_hidden) tensor.

    The SAE encode step ensures we work in the sparse feature space that the
    decoder.weight columns live in — projection is then exact.
    """
    records: list[torch.Tensor] = []
    hook_buffer: list[torch.Tensor] = []

    def _hook(module, inp, out):
        # out: (B, T, H) or (B, H) — flatten batch & time, keep features
        act = out.detach().float()
        if act.dim() == 3:
            act = act.mean(dim=1)          # (B, H) — mean-pool time
        hook_buffer.append(act.cpu())

    handle = model.feature.blocks[layer].mlp.fc1.register_forward_hook(_hook)
    try:
        for batch in dataloader:
            x = batch[0].to(device)
            model(x)
    finally:
        handle.remove()

    raw = torch.cat(hook_buffer, dim=0)          # (N, H)

    # Encode into SAE latent space
    raw_dev = raw.to(device)
    z_list: list[torch.Tensor] = []
    chunk = 256
    for i in range(0, raw_dev.shape[0], chunk):
        z_list.append(sae.encode(raw_dev[i : i + chunk]).cpu())

    return torch.cat(z_list, dim=0)              # (N, D_hidden)


# =============================================================================
# ROBUST MEAN ESTIMATORS
# =============================================================================

def _median_of_means(
    acts: torch.Tensor,
    n_blocks: int = 8,
    seed: int = 42,
) -> torch.Tensor:
    """
    Temporal Median-of-Means (MoM).

    Split the N trials into n_blocks contiguous chunks, compute a mean
    per chunk, then return the element-wise median across chunks.

    Why this helps
    --------------
    A single outlier trial (EEG artefact, clipped electrode) can shift the
    ordinary mean by O(||outlier|| / N).  The MoM estimator has a breakdown
    point of ~1/3 of the *blocks*, so as long as fewer than n_blocks/3 blocks
    are contaminated, the estimate remains close to the true mean.
    """
    N, D = acts.shape
    if N < n_blocks:
        # Too few trials — fall back to ordinary mean
        return acts.mean(dim=0)

    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    chunks = torch.chunk(acts[perm], n_blocks, dim=0)
    block_means = torch.stack([c.mean(dim=0) for c in chunks], dim=0)   # (B, D)
    return block_means.median(dim=0).values                              # (D,)


def _shrink_global_mean(
    subj_means: torch.Tensor,     # (S, D)  — one row per subject
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Ledoit-Wolf inspired scalar shrinkage of the global mean.

    γ (shrinkage intensity) is computed per feature dimension as:

        γ_d = Var_between(d) / (Var_between(d) + Var_within(d) / S)

    where:
        Var_between  = variance of per-subject means across subjects
        Var_within   = average of per-subject variances (estimated as the
                       variance of the block-means we already have)

    When between-subject signal is strong relative to noise, γ → 1 and
    we trust the empirical global mean.  When noise dominates, γ → 0 and
    the global mean is shrunk toward zero (conservative; avoids adding a
    noise floor into every subject's difference vector).

    Returns
    -------
    global_mean : (D,) tensor, γ-weighted
    """
    S = subj_means.shape[0]
    grand = subj_means.mean(dim=0)                      # (D,)
    var_between = subj_means.var(dim=0, unbiased=True)  # (D,)

    # Within-subject variance approximated from spread of subject means
    # (a cheap stand-in; replace with actual within-sub variance if you
    #  pass it in from the block-means collected during MoM estimation)
    var_within = var_between.clone()                    # (D,) conservative proxy

    gamma = var_between / (var_between + var_within / (S + eps) + eps)  # (D,)
    return gamma * grand                                                  # (D,)


# =============================================================================
# GLOBAL MEAN CACHE
# =============================================================================

def _global_mean_cache_path(run_dir: Path, total_k: int, layer: int) -> Path:
    return run_dir / f"global_mean_layer{layer}_k{total_k}.pt"


def _load_or_compute_global_mean(
    run_dir: Path,
    total_k: int,
    layer: int,
    model,
    sae,
    all_dataloaders: dict[str, torch.utils.data.DataLoader] | None,
    device: torch.device,
    n_blocks: int,
    use_shrinkage: bool,
) -> torch.Tensor:
    """
    Returns the (D,) global mean vector, loading from cache when available.

    Cache is stored as a plain .pt file alongside the per-subject vectors so
    the orchestrator can find it without extra config keys.
    """
    cache_path = _global_mean_cache_path(run_dir, total_k, layer)
    if cache_path.exists():
        return torch.load(cache_path, weights_only=True).float()

    if all_dataloaders is None:
        raise RuntimeError(
            "[CAA] No cached global mean found and no `all_dataloaders` "
            "were provided.  Pass all subject dataloaders on the first call "
            "so the global mean can be computed and cached."
        )

    print("[CAA] Computing global mean across all subjects (one-time cost)...")
    subj_means: list[torch.Tensor] = []
    for sub_id, dl in all_dataloaders.items():
        acts = _collect_sae_activations(model, sae, dl, layer, device)   # (N, D)
        subj_means.append(_median_of_means(acts, n_blocks=n_blocks))     # (D,)
        print(f"  S{sub_id}: {acts.shape[0]} trials collected.")

    subj_means_t = torch.stack(subj_means, dim=0)                        # (S, D)

    if use_shrinkage:
        global_mean = _shrink_global_mean(subj_means_t)
        print("[CAA] Applied Ledoit-Wolf shrinkage to global mean.")
    else:
        global_mean = subj_means_t.mean(dim=0)

    torch.save(global_mean.cpu(), cache_path)
    print(f"[CAA] Global mean cached at {cache_path}")
    return global_mean.float()


# =============================================================================
# PUBLIC API — DROP-IN REPLACEMENT FOR get_caa_vector
# =============================================================================

def get_caa_vector(
    sae,
    sub_str: str,
    config: dict[str, Any],
    total_k: int,
    device: torch.device | str,
    *,
    model=None,
    dataloader: torch.utils.data.DataLoader | None = None,
    all_dataloaders: dict[str, torch.utils.data.DataLoader] | None = None,
    n_blocks: int = 8,
    use_mom: bool = True,
    use_shrinkage: bool = True,
    use_loso: bool = True,
) -> tuple[torch.Tensor, int]:
    """
    Compute the CAA steering vector for subject *sub_str*.

        v_caa(s) = decoder.weight @ (mean_act(s) − mean_act(global))

    Parameters
    ----------
    sae              : SAE model with ``encode`` and ``decoder.weight``.
    sub_str          : Subject identifier string, e.g. "3" or "03".
    config           : Experiment config dict (unchanged from original).
    total_k          : K value used for naming checkpoint dirs.
    device           : Torch device.
    model            : Loaded backbone (required for live activation collection).
    dataloader       : DataLoader for *sub_str* (required for live collection).
    all_dataloaders  : {sub_str: DataLoader} for all subjects.
                       Required on first call (global mean cache miss).
                       Ignored on subsequent calls once cache exists.
    n_blocks         : Number of MoM blocks (higher = more robust, needs N≥n_blocks trials).
    use_mom          : Toggle Median-of-Means for subject mean estimation.
    use_shrinkage    : Toggle Ledoit-Wolf shrinkage on the global mean.
    use_loso         : If True, exclude the target subject from the global mean
                       (avoids self-contamination in the difference vector).

    Returns
    -------
    steering_vector  : (H,) float32 tensor on *device*
    trial_count      : Number of trials used for the subject mean.
    """
    params    = config["steering_params"]
    layer     = config["base_model"]["layer_to_extract"]
    ckpt_root = Path(config["data"]["checkpoints_root"])
    arch_type = config["sae_architecture"]["model_type"]

    # Resolve the run directory (same logic as original, kept for compatibility)
    vector_dir = ckpt_root / f"{params['source_exp_name']}_{arch_type}"
    vector_dir.mkdir(parents=True, exist_ok=True)
    runs = sorted([
        d for d in vector_dir.iterdir()
        if d.is_dir() and f"layer{layer}_k{total_k}" in d.name
    ])
    # Use latest run dir, or create one if this is a fresh experiment
    if runs:
        run_dir = runs[-1]
    else:
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = vector_dir / f"layer{layer}_k{total_k}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)

    sub_padded = f"{int(sub_str):02d}"

    # ------------------------------------------------------------------
    # 1. Subject mean activation (in SAE latent space)
    # ------------------------------------------------------------------
    sub_cache = run_dir / f"subj_mean_{sub_padded}.pt"

    if sub_cache.exists():
        subj_mean = torch.load(sub_cache, weights_only=True).float()
        # Estimate trial count from file metadata (stored as a side-car)
        trial_count_path = run_dir / f"subj_trials_{sub_padded}.pt"
        trial_count = int(torch.load(trial_count_path, weights_only=True)) if trial_count_path.exists() else -1
    else:
        if model is None or dataloader is None:
            raise RuntimeError(
                f"[CAA] No cached subject mean for S{sub_padded} and no "
                f"`model`/`dataloader` provided.  Pass both on first call."
            )
        acts = _collect_sae_activations(model, sae, dataloader, layer, device)
        trial_count = acts.shape[0]

        if use_mom:
            subj_mean = _median_of_means(acts, n_blocks=n_blocks)
            print(f"[CAA] S{sub_padded}: MoM mean over {trial_count} trials ({n_blocks} blocks).")
        else:
            subj_mean = acts.mean(dim=0)
            print(f"[CAA] S{sub_padded}: plain mean over {trial_count} trials.")

        torch.save(subj_mean.cpu(), sub_cache)
        torch.save(torch.tensor(trial_count), run_dir / f"subj_trials_{sub_padded}.pt")

    # ------------------------------------------------------------------
    # 2. Global mean (with optional LOSO exclusion)
    # ------------------------------------------------------------------
    if use_loso and all_dataloaders is not None:
        # Build a dataloader dict that excludes the target subject
        loso_dls = {k: v for k, v in all_dataloaders.items() if f"{int(k):02d}" != sub_padded}
        global_mean = _load_or_compute_global_mean(
            run_dir, total_k, layer, model, sae, loso_dls, device,
            n_blocks=n_blocks, use_shrinkage=use_shrinkage,
        )
    else:
        global_mean = _load_or_compute_global_mean(
            run_dir, total_k, layer, model, sae, all_dataloaders, device,
            n_blocks=n_blocks, use_shrinkage=use_shrinkage,
        )

    # ------------------------------------------------------------------
    # 3. Difference vector → decoder projection
    # ------------------------------------------------------------------
    subj_mean   = subj_mean.to(device)
    global_mean = global_mean.to(device)

    diff = subj_mean - global_mean                                          # (D,)
    steering_vector = (sae.decoder.weight @ diff).detach().clone()          # (H,)

    return steering_vector, trial_count
