import io
import os
import math
import time
import json
import glob
from collections import defaultdict, deque
import datetime
import numpy as np
from timm.utils import get_state_dict

from pathlib import Path
import argparse

import torch
import torch.distributed as dist
from torch import nn
from torch import inf
import h5py
import tqdm 

import pickle
from scipy.signal import resample
from pyhealth.metrics import binary_metrics_fn, multiclass_metrics_fn
import pandas as pd
import pathlib


def load_evaluation_data(subject_id, layer, data_name='AJILE12'):
    """
    Loads EEG data, runs LaBraM, catches specific layer activations, 
    and returns variables ready for downstream SAE profiling.
    """
    # LOCAL IMPORT: This breaks the circular import loop!
    from models.labram_fine_tuned import LitEEGPTCausal
    
    device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
    id_str = f"{subject_id:02d}"

    data_path = f"/net/inltitan1.epfl.ch/scratch2/david/SAE_EEG/data/{data_name}/"
    ckpt_path = f"/net/inltitan1.epfl.ch/scratch2/david/SAE_EEG/data/LaBraM_base_200_AJILE12/.checkpoints/LaBraM_ecog_{subject_id:02d}.ckpt"

    # Load data matrices
    eval_x = np.load(os.path.join(data_path, f"EC{id_str}", 'X_val.npy'))
    eval_dataset = torch.utils.data.TensorDataset(torch.tensor(eval_x, dtype=torch.float32))
    eval_loader = torch.utils.data.DataLoader(eval_dataset, batch_size=256, shuffle=False)

    # Initialize Base Model
    labram_model = LitEEGPTCausal(channels=eval_x.shape[1], time_steps=eval_x.shape[2])
    labram_model.load_state_dict(torch.load(ckpt_path, map_location=device))
    labram_model.eval()
    labram_model.requires_grad_(False)
    labram_model.to(device)

    # Hook assembly setup
    activations = []
    def capture_hook(module, input, output):
        activations.append(output.detach().cpu())

    hook_handle = labram_model.feature.blocks[layer].mlp.fc1.register_forward_hook(capture_hook)

    print(f"Generating activation weights for subject {subject_id}...")
    for batch in tqdm.tqdm(eval_loader, desc="Forward Hook Pass"):
        x = batch[0].to(device)
        labram_model(x)
        
    hook_handle.remove()
    all_activations = torch.cat(activations, dim=0)

    return all_activations, eval_loader, labram_model

class SAEWrapper(nn.Module):
    def __init__(self, original_fc1, sae_model):
        super().__init__()
        self.original_fc1 = original_fc1
        self.sae = sae_model

    def forward(self, x):
        # 1. Couche originale
        out = self.original_fc1(x)
        # 2. Reconstruction SAE
        with torch.no_grad():
            shape = out.shape
            flat_act = out.reshape(-1, shape[-1]) 
            recons_flat, _ = self.sae(flat_act)
            recons = recons_flat.reshape(shape)
        return recons
    
def merge_and_export_results(exp_name, output_filename="export.csv"):
    root_path = Path(f"./.results/{exp_name}")
    
    all_dfs = []

    csv_files = list(root_path.glob("subject_*_summarys"))
    
    if not csv_files:
        print(f"Aucun fichier trouvé dans {root_path}")
        return None

    for file_path in csv_files:
        # Extraction de l'ID du sujet depuis le nom du fichier (ex: subject_1_summary -> 1)
        subject_id = file_path.name.split('_')[1]
        
        # Lecture du CSV
        df_temp = pd.read_csv(file_path)
        
        # Ajout de la colonne Subject pour garder la trace de la source
        df_temp.insert(0, 'Subject', subject_id)
        
        all_dfs.append(df_temp)
    
    # Fusion de tous les dataframes
    final_df = pd.concat(all_dfs, ignore_index=True)
    
    # Exportation dans le même dossier
    output_path = root_path / output_filename
    final_df.to_csv(output_path, index=False)
    
    print(f"Fusion terminée : {len(csv_files)} fichiers fusionnés dans {output_path}")
    return final_df
        
######## 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def find_ckpt(path):
    p = pathlib.Path(path)
    ret = p.rglob("*.ckpt")
    last = None
    for item in ret:
        last = item
    return str(last)

def get_avg_results(results):
    avg_result = defaultdict(lambda: [0.0,0])
    for x in results:
        for k in x.keys():
            s = avg_result[k]
            s[0] += x[k]
            s[1] += 1
    for k in avg_result.keys():
        avg_result[k][0] /= avg_result[k][1]   
    return avg_result

class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        # if not is_dist_avail_and_initialized():
        #     return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)

class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = [
            header,
            '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
            'data: {data}'
        ]
        if torch.cuda.is_available():
            log_msg.append('max mem: {memory:.0f}')
        log_msg = self.delimiter.join(log_msg)
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=torch.cuda.max_memory_allocated() / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {} ({:.4f} s / it)'.format(
            header, total_time_str, total_time / len(iterable)))

def get_metrics(output, target, metrics, is_binary, threshold=0.5):
    if is_binary:
        if 'roc_auc' not in metrics or sum(target) * (len(target) - sum(target)) != 0:  # to prevent all 0 or all 1 and raise the AUROC error
            results = binary_metrics_fn(
                target,
                output,
                metrics=metrics,
                threshold=threshold,
            )
        else:
            results = {
                "accuracy": 0.0,
                "balanced_accuracy": 0.0,
                "pr_auc": 0.0,
                "roc_auc": 0.0,
            }
    else:
        results = multiclass_metrics_fn(
            target, output, metrics=metrics
        )
    return results

@torch.no_grad()
def evaluate(data_loader, model, device, step_fn, header='Test:', metrics=['acc'], is_binary=True, use_amp=True):
    
    if is_binary:
        criterion = torch.nn.BCEWithLogitsLoss()
    else:
        criterion = torch.nn.CrossEntropyLoss()

    metric_logger = MetricLogger(delimiter="  ")
    #header = 'Test:'

    # switch to evaluation mode
    model.eval()
    model.to(device)
    pred = []
    true = []
    for step, batch in enumerate(metric_logger.log_every(data_loader, 10, header)):
        EEG = batch[0].to(device, non_blocking=True)
        target = batch[-1]
        target = target.to(device, non_blocking=True)
        if is_binary:
            target = target.float().unsqueeze(-1)
        
        # compute output
        if use_amp:
            with torch.cuda.amp.autocast():
                output = step_fn(model, EEG)
                loss = criterion(output, target)
        else:
            output = step_fn(model, EEG)
            loss = criterion(output, target)
        
        if is_binary:
            output = torch.sigmoid(output).cpu()
        else:
            output = output.cpu()
        target = target.cpu()

        results = get_metrics(output.numpy(), target.numpy(), metrics, is_binary)
        pred.append(output)
        true.append(target)

        batch_size = EEG.shape[0]
        metric_logger.update(loss=loss.item())
        for key, value in results.items():
            metric_logger.meters[key].update(value, n=batch_size)
        #metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
    # gather the stats from all processes
    # metric_logger.synchronize_between_processes()
    print('* loss {losses.global_avg:.3f}'
          .format(losses=metric_logger.loss))
    
    pred = torch.cat(pred, dim=0).numpy()
    true = torch.cat(true, dim=0).numpy()

    ret = get_metrics(pred, true, metrics, is_binary, 0.5)
    ret['loss'] = metric_logger.loss.global_avg
    return ret