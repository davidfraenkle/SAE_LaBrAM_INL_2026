# 2026spring_SAE_for_neural_decoding

## Overview

This repository contains a modular, end-to-end machine learning pipeline for neural decoding and interpretability using Sparse Autoencoders (SAEs). Designed specifically for continuous ECoG data (e.g., the AJILE12 dataset), the framework isolates structural neural invariants across multiple human subjects. 

It supports both **Intra-Subject** (session-specific) and **Cross-Subject** architectures, introducing a proposed **Partitioned SAE (P-SAE)** that explicitly splits hidden dimensions into universal and subject-specific subspaces to ensure subject-specific representations. The framework also features dynamic data routing, automated temporal holdouts (`N-2-1-1`), and advanced **Triplet Steering** (Zero-Shot and Few-Shot) for cross-subject intervention.

![P-SAE Sample Specific Neurons](/notebooks/media/P-SAE_sample_specific_neurons.png)

---

## 🏗️ Repository Structure & Core Modules

The codebase is strictly decoupled into data preparation, model training, interpretability extraction, and intervention testing. All modules are driven by a centralized YAML configuration system.

### 1. Data Processing (`src/data_processing/`)
* **`dandi_load.py`**: Downloads raw DANDI `.pt` files.
* **`prep_linear_probe.py`**: Aggregates raw DANDI `.pt` chunks into structured `.npy` arrays. Implements explicit chronological splitting to prevent temporal data leakage and support cross-session evaluation.
* **`cross_loader.py`**: Dynamically pools multiple subject matrices into unified tensors for universal cross-subject modeling and cache management.

### 2. Model Training (`scripts/`)
* **`train_labram.py`**: Trains the baseline `LitEEGPTCausal` models. Routes automatically between single-subject looping and massive cross-subject pooled training.
* **`train_sae.py`**: The core SAE engine. Supports standard `AnthropicTopK_SAE` and custom `HardRoutedPartition_SAE` architectures with dynamic overlap penalty calculation. The proposed Partitioned SAE (P-SAE) explicitly splits hidden dimensions into subject-specific and universal subspaces, enforcing orthogonalization of subject neuron activations via an auxiliary overlap loss and applying Top-K activation separately per subspace.

### 3. Interpretability & Feature Extraction (`scripts/`)
* **`run_caa.py`**: Generates Contrastive Activation Addition (CAA) steering vectors. Now supports **Triplet Orthogonal Scrubbing**:
  * *Mode A*: Masked Zero-Shot Scrubbing (requires `HardRoutedPartition`).
  * *Mode B*: Unmasked Few-Shot Scrubbing (standard Top-K).
* **`run_correlations.py`**: Calculates massively parallelized Pearson correlations and Z-scores. Supports continuous Triplet Correlation steering trajectories.
* **`run_shapley.py`**: Computes SHAP values to determine feature impact thresholds via `shap.GradientExplainer`.
* **`run_leiden.py`**: Builds global Neuron x Subject adjacency matrices and executes Leiden community clustering.

### 4. Evaluation & Intervention (`scripts/`)
* **`run_eval.py`**: Measures SAE quality through mathematical completeness (MSE, L0) and functional intervention (KL Divergence). Automatically computes the **Global Alignment Purity Score** to categorize Universal, Specific, Noisy, and Dead neurons in cross-subject models.
* **`run_steering.py`**: Injects targeted latent vectors into the base model at inference time. Features an **Auto-Launch Gatekeeper** that will automatically trigger `run_caa.py` or `run_correlations.py` if the requested vectors do not yet exist on disk.

### 5. Utilities & Notebooks (`src/utils/`, `notebooks/`)
* **`analytics.py`**: A suite of data-loading functions designed to aggregate fragmented subject CSVs into unified pandas DataFrames for Jupyter Notebook visualization, along with RunAI extraction tools.
* **`sae_eval.ipynb`**: Interactive notebook for the evaluation of P-SAE and Top-K SAE runs on validation sets. 
* **`steering.ipynb`**: Interactive notebook for analyzing directional steering and cross-alignment via Contrastive Activation Addition (CAA) on both P-SAE and Top-K models.

---

## ⚙️ Configuration & Execution

The entire pipeline is controlled via YAML configuration files located in the `configs/` directory. The launch configurations are organized into specific subdirectories based on the task:

* **Base Models:** `configs/train_labaram/`
* **SAE Models:** `configs/train_sae/`
* **Steering & Interventions:** `configs/steering/`
  * Directional Steering: `configs/steering/directional/`
  * Cross-Alignment (CAA): `configs/steering/cross-align/`

### Dynamic CLI Overrides

You do not need to edit YAML files to sweep parameters. The orchestrators utilize a dynamic parser (`parse_dynamic_config`) that intercepts command-line arguments using dot-notation.

**Basic Execution Examples:**

```bash
# Train a Base Model
python -m scripts.train_labram --config configs/train_labaram/cross_subject.yaml

# Train topK SAE
python -m scripts.train_sae --config configs/train_sae/cross_subject.yaml


# Cross-Subject Directional Steering
python -m scripts.run_steering --config configs/steering/directional/topk_dir0.yaml

# Run Cross-Alignment Steering
python -m scripts.run_steering --config configs/steering/cross-align/align.yaml
```

---

## 📄 License

This project is released under the [MIT License](LICENSE).

Code under `src/Modules/` is adapted from third-party projects (LaBraM, EEGPT, BSIformer) and remains subject to its original licenses. Pretrained LaBraM weights are not included; download them from the official LaBraM repository and place them in `pretrained_models/`.
