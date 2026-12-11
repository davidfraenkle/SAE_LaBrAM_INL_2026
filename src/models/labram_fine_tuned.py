import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from timm.models import create_model
import numpy as np

import src.Modules.LaBraM.modeling_finetune 
from src.utils.eval import get_metrics

class LitEEGPTCausal(pl.LightningModule):
    def __init__(self, channels, time_steps, feature_model, max_lr=None, steps_per_epoch=None, max_epochs=None):
        super().__init__() 

        self.channels = channels
        self.time_steps = time_steps
        self.max_lr = max_lr
        self.steps_per_epoch = steps_per_epoch
        self.max_epochs = max_epochs
        
        self.feature = feature_model
        
        # --- FULL FINE-TUNING: Backbone is now active ---
        # The loop setting requires_grad=False has been removed.
        # The feature extractor will now learn alongside the head.

        # Dynamic head calculation
        T = self.time_steps
        dummy_x = torch.zeros(1, self.channels, T // 200, 200)
        with torch.no_grad():
            dummy_output = self.feature.forward_features(
                dummy_x, 
                input_chans=[i for i in range(channels + 1)], 
                return_all_tokens=True
            )
            dynamic_in_features = dummy_output.flatten(1).shape[1]

        self.feature_norm = torch.nn.LayerNorm(dynamic_in_features)
        
        # Properly instantiate Dropout in the init block
        self.dropout = torch.nn.Dropout(p=0.5)
        
        self.head = torch.nn.Linear(dynamic_in_features, 2)
        
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.running_scores = {"train":[], "valid":[], "test":[]}
        self.is_sanity = True

    @staticmethod
    def load_pretrained_model(model_path, device="cuda"):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        new_checkpoint = {k.replace('student.', ''): v for k, v in checkpoint['model'].items() if k.startswith('student.')}
                
        model = create_model("labram_base_patch200_200", 
                            qkv_bias=False, rel_pos_bias=True, num_classes=2,
                            drop_rate=0.0, drop_path_rate=0.1, attn_drop_rate=0.0,
                            drop_block_rate=None, use_mean_pooling=True,
                            init_scale=0.001, use_rel_pos_bias=True,
                            use_abs_pos_emb=True, init_values=0.1)
        
        model.load_state_dict(new_checkpoint, strict=False)
        return model

    def forward(self, x): 
        x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0)
        
        B, C, T = x.shape
        if T % 200 != 0: 
            T_new = T - (T % 200)
            x = x[:, :, :T_new]
            T = T_new
            
        x = x.reshape((B, C, T // 200, 200))
        
        # --- FULL FINE-TUNING: Removed torch.no_grad() and .eval() ---
        # The computational graph is now maintained through the entire Transformer
        pred = self.feature.forward_features(x, input_chans=[i for i in range(C + 1)], return_all_tokens=True)
        
        pred = pred.flatten(1)
        pred = self.feature_norm(pred)
        pred = self.dropout(pred)
        pred = self.head(pred)
        
        return x, pred
        
    def training_step(self, batch, batch_idx):
        x, y = batch[0], batch[1]
        label = y.long()
        
        x, logit = self.forward(x)
        loss = self.loss_fn(logit, label)
        
        preds = torch.argmax(logit, dim=-1)
        accuracy = (preds == label).float().mean()
        
        self.log('train_loss', loss, on_epoch=True, on_step=False)
        self.log('train_acc', accuracy, on_epoch=True, on_step=False)
        
        return loss
        
    def on_validation_epoch_start(self) -> None:
        self.running_scores["valid"]=[]
        return super().on_validation_epoch_start()
        
    def on_validation_epoch_end(self) -> None:
        if self.is_sanity:
            self.is_sanity=False
            return super().on_validation_epoch_end()
            
        if not self.running_scores["valid"]:
            return super().on_validation_epoch_end()
            
        label, y_score = [], []
        for x, y in self.running_scores["valid"]:
            label.append(x)
            y_score.append(y)
            
        label = torch.cat(label, dim=0).numpy()
        y_score = torch.cat(y_score, dim=0).numpy()
        
        if np.isnan(y_score).any():
            print("\n[WARNING] NaNs detected in y_score. Replacing with 0.0 to prevent crash.")
            y_score = np.nan_to_num(y_score, nan=0.0)
            
        metrics = ["accuracy", "balanced_accuracy", "precision", "recall", "cohen_kappa", "f1", "roc_auc"]
        results = get_metrics(y_score, label, metrics, True)
        
        for key, value in results.items():
            self.log('valid_'+key, value, on_epoch=True, on_step=False, sync_dist=True)
            
        print(f"\nEpoch Validation -> ROC_AUC: {results['roc_auc']:.4f} | ACC: {results['accuracy']:.4f}")
        return super().on_validation_epoch_end()
    
    def validation_step(self, batch, batch_idx):
        x, y = batch[0], batch[1]
        label = y.long()
        
        x, logit = self.forward(x)
        loss = self.loss_fn(logit, label)
        accuracy = ((torch.argmax(logit, dim=-1)==label)*1.0).mean()
        
        self.log('valid_loss', loss, on_epoch=True, on_step=False)
        self.log('valid_acc', accuracy, on_epoch=True, on_step=False)

        y_score = torch.softmax(logit, dim=-1)[:, 1]
        self.running_scores["valid"].append((label.clone().detach().cpu(), y_score.clone().detach().cpu()))
        return loss
    
    def configure_optimizers(self):
        # --- FULL FINE-TUNING: Pass the backbone parameters back to the optimizer ---
        optimizer = torch.optim.AdamW(
            list(self.head.parameters()) + 
            list(self.feature_norm.parameters()) + 
            list(self.feature.parameters()),
            weight_decay=0.1
        )
        
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=self.max_lr, 
            steps_per_epoch=self.steps_per_epoch, 
            epochs=self.max_epochs, 
            pct_start=0.2
        )
        
        lr_dict = {
            'scheduler': lr_scheduler, 
            'interval': 'step',
            'frequency': 1, 
            'monitor': 'valid_loss', 
            'strict': False, 
            'name': None, 
        }
      
        return (
            {'optimizer': optimizer, 'lr_scheduler': lr_dict},
        )