import os
from pathlib import Path

_cache_dir = os.path.abspath("./.local_cache")
Path(_cache_dir).mkdir(parents=True, exist_ok=True)

os.environ["HOME"] = _cache_dir
os.environ["XDG_CACHE_HOME"] = _cache_dir
os.environ["XDG_CONFIG_HOME"] = _cache_dir
os.environ["WANDB_DIR"] = _cache_dir
os.environ["HF_HOME"] = _cache_dir

import math
import torch
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger, CSVLogger
import wandb

from src.models.labram_fine_tuned import LitEEGPTCausal 

def train_labram_model(
    train_ds, valid_ds, config: dict, run_name: str, save_path: Path, verbose: bool = False
):
    """
    Core engine: Handles PyTorch Lightning setup and Full Fine-Tuning execution.
    """
    hparams = config['hyperparameters']
    hw = config['hardware']
    
    sample = train_ds[0]
    sample_x = sample[0]
    channels, time_steps = sample_x.shape
    
    if verbose: 
        print(f"[{run_name}] Inferred shape: {channels} channels, {time_steps} time steps")

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=hparams['batch_size'], num_workers=hw['num_workers'], shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_ds, batch_size=hparams['batch_size'], num_workers=hw['num_workers'], shuffle=False)

    steps_per_epoch = math.ceil(len(train_loader))

    model_path = config.get('base_model', {}).get('pretrained_path', './pretrained_models/labram-base.pth') 

    if verbose:
        print(f"[{run_name}] Loading pretrained backbone from {model_path}...")
    
    backbone = LitEEGPTCausal.load_pretrained_model(model_path, device=hw['device'])

    model = LitEEGPTCausal(
        channels=channels, 
        time_steps=time_steps, 
        feature_model=backbone,
        max_lr=hparams['max_lr'], 
        steps_per_epoch=steps_per_epoch, 
        max_epochs=hparams['max_epochs']
    )

    wandb_logger = WandbLogger(project=config['experiment']['project'], name=run_name, log_model=False)
    wandb_logger.log_hyperparams({
        "batch_size": hparams['batch_size'], "max_lr": hparams['max_lr'], 
        "max_epochs": hparams['max_epochs'], "channels": channels
    })

    log_dir = save_path.parent
    tb_logger = TensorBoardLogger(save_dir=log_dir, name="tensorboard_logs")
    csv_logger = CSVLogger(save_dir=log_dir, name="csv_logs")

    trainer = pl.Trainer(
        accelerator=hw['accelerator'], 
        devices=hw['devices'], 
        max_epochs=hparams['max_epochs'],
        accumulate_grad_batches=hparams.get('accumulate_grad_batches', 1),
        enable_checkpointing=False, 
        log_every_n_steps=10, 
        logger=[wandb_logger, tb_logger, csv_logger],
        callbacks=[
            pl.callbacks.LearningRateMonitor(logging_interval='epoch'),
            EarlyStopping(monitor="valid_loss", patience=30, mode="min")
        ]
    )

    trainer.fit(model, train_loader, valid_loader)
    torch.save(model.state_dict(), save_path)
    
    wandb_logger.experiment.finish()
    wandb.finish()
    
    if verbose: 
        print(f"[{run_name}] Model weights successfully saved to {save_path}")