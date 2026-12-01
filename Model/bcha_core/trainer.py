import torch
import torch.nn as nn
from tqdm import tqdm

from bcha_core.config import Config
from bcha_core.kinematics import KinematicEngine

class MaskedMultiTaskLoss(nn.Module):
    def __init__(self, class_weights=None):
        super().__init__()
        self.criterion_ex = nn.CrossEntropyLoss(weight=class_weights)
        # BCEWithLogitsLoss requires unnormalized logits. Masks handle the ignoring.
        self.criterion_rep = nn.BCEWithLogitsLoss(reduction='none') 
        self.criterion_reg = nn.MSELoss(reduction='none')

    def forward(self, preds, batch):
        # 1. Exercise Recognition (All datasets have labels)
        loss_ex = self.criterion_ex(preds['exercise'], batch['ex_label'])
        
        # 2. Repetition Phase (Masked per frame)
        # preds['reps'] is [B, T], batch['rep_target'] is [B, T], mask is [B, T]
        B, T = batch['rep_target'].shape
        loss_rep_raw = self.criterion_rep(preds['reps'], batch['rep_target'])
        loss_rep = (loss_rep_raw * batch['rep_mask']).sum() / (batch['rep_mask'].sum() + 1e-8)
        
        # 3. Quality Score (Masked per sequence)
        # Quality loss is architecturally disabled pending real ground truth.
        loss_qlt = torch.tensor(0.0, device=preds['exercise'].device, requires_grad=True)
        
        # 4. HR-derived Physiological Exertion Proxy (Masked per sequence)
        loss_exe_raw = self.criterion_reg(preds['exertion'], batch['exe_target'])
        loss_exe = (loss_exe_raw * batch['exe_mask']).sum() / (B + 1e-8)
        
        total_loss = loss_ex + loss_rep + loss_qlt + loss_exe
        return total_loss, {
            'loss_ex': loss_ex.item(),
            'loss_rep': loss_rep.item(),
            'loss_qlt': loss_qlt.item(),
            'loss_exe': loss_exe.item()
        }

def train_one_epoch(model, dataloader, optimizer, criterion, kinematic_engine, device):
    model.train()
    total_loss = 0
    metrics_sum = {'loss_ex': 0, 'loss_rep': 0, 'loss_qlt': 0, 'loss_exe': 0}
    
    # ---- TELEMETRY AGGREGATORS ----
    all_logits = []
    all_probs = []
    total_frames = 0
    valid_frames = 0
    grad_norms = []
    # -------------------------------
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        # Move everything to device
        cls_poses = batch['cls_poses'].to(device)
        ex_labels = batch['ex_label'].to(device)
        
        optimizer.zero_grad()
        
        # --- 1. Classification Forward ---
        with torch.no_grad():
            bio_cls = kinematic_engine(cls_poses) if model.ablation_mode != 'baseline' else None
            
        preds_cls = model(cls_poses, bio_cls)
        out_ex = preds_cls['exercise']
        loss_ex = criterion.criterion_ex(out_ex, ex_labels)
        
        total_batch_loss = loss_ex
        metrics_sum['loss_ex'] += loss_ex.item()
        
        # --- 2. Repetition Forward (if multitask) ---
        loss_rep_val = 0.0
        if model.ablation_mode != 'kin_only_classification':
            rep_windows = batch['rep_windows'].to(device)
            rep_target = batch['rep_target'].to(device)
            rep_mask = batch['rep_mask'].to(device)
            
            B_windows = rep_windows.shape[0]
            chunk_size = 32
            loss_rep = 0.0
            
            for i in range(0, B_windows, chunk_size):
                chunk_rep_windows = rep_windows[i:i+chunk_size]
                chunk_rep_target = rep_target[i:i+chunk_size]
                chunk_rep_mask = rep_mask[i:i+chunk_size]
                
                with torch.no_grad():
                    chunk_bio_rep = kinematic_engine(chunk_rep_windows) if model.ablation_mode != 'baseline' else None
                    
                preds_rep = model(chunk_rep_windows, chunk_bio_rep)
                out_rep = preds_rep['reps'] # [chunk_size, SEQ_LEN]
                
                # ---- DIAGNOSTIC LOGIT TELEMETRY ----
                with torch.no_grad():
                    mask_bool = chunk_rep_mask > 0
                    valid_out = out_rep[mask_bool]
                    if valid_out.numel() > 0:
                        all_logits.append(valid_out.detach().cpu())
                        all_probs.append(torch.sigmoid(valid_out).detach().cpu())
                total_frames += chunk_rep_mask.numel()
                valid_frames += chunk_rep_mask.sum().item()
                # ------------------------------------
                
                T_windows = chunk_rep_target.shape[1]
                loss_rep_raw = criterion.criterion_rep(out_rep, chunk_rep_target)
                chunk_loss_rep = (loss_rep_raw * chunk_rep_mask).sum() / (chunk_rep_mask.sum() + 1e-8)
                loss_rep = loss_rep + chunk_loss_rep
            
            total_batch_loss = total_batch_loss + loss_rep
            loss_rep_val = loss_rep.item()
            metrics_sum['loss_rep'] += loss_rep_val
            
        total_batch_loss.backward()
        
        # ---- GRADIENT TELEMETRY ----
        if hasattr(model, 'head_rep') and model.head_rep is not None:
            rep_params = [p for p in model.head_rep.parameters() if p.grad is not None]
            if len(rep_params) > 0:
                gnorm = torch.norm(torch.stack([torch.norm(p.grad.detach(), 2) for p in rep_params]), 2).item()
                grad_norms.append(gnorm)
        # ----------------------------
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += total_batch_loss.item()
        
        pbar.set_postfix({'Ex': f"{loss_ex.item():.4f}", 'Rep': f"{loss_rep_val:.4f}"})
        
    avg_metrics = {k: v / len(dataloader) for k, v in metrics_sum.items()}
    avg_metrics['total'] = total_loss / len(dataloader)
    
    # ---- FINALIZE TELEMETRY ----
    import numpy as np
    if len(all_logits) > 0:
        all_logits_cat = torch.cat(all_logits).numpy()
        all_probs_cat = torch.cat(all_probs).numpy()
        avg_metrics['train_rep_logit_mean'] = float(np.mean(all_logits_cat))
        avg_metrics['train_rep_logit_std'] = float(np.std(all_logits_cat))
        avg_metrics['train_rep_logit_min'] = float(np.min(all_logits_cat))
        avg_metrics['train_rep_logit_max'] = float(np.max(all_logits_cat))
        avg_metrics['train_rep_prob_mean'] = float(np.mean(all_probs_cat))
        avg_metrics['train_rep_prob_std'] = float(np.std(all_probs_cat))
    else:
        for k in ['train_rep_logit_mean', 'train_rep_logit_std', 'train_rep_logit_min', 'train_rep_logit_max', 'train_rep_prob_mean', 'train_rep_prob_std']:
            avg_metrics[k] = 0.0
            
    avg_metrics['train_rep_valid_fraction'] = float(valid_frames / total_frames) if total_frames > 0 else 0.0
    avg_metrics['rep_head_grad_norm'] = float(np.mean(grad_norms)) if len(grad_norms) > 0 else 0.0
    # ----------------------------
    
    return avg_metrics
