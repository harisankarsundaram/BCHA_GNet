import os
import sys
import json
import csv
import torch
import numpy as np
import scipy.stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from collections import defaultdict

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from bcha_core.dataset import create_unified_dataloaders

def save_csv(path, dict_list):
    if not dict_list: return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=dict_list[0].keys())
        writer.writeheader()
        writer.writerows(dict_list)

def _compute_derivatives(x, dt_tensor):
    v = torch.zeros_like(x)
    a = torch.zeros_like(x)
    j = torch.zeros_like(x)
    if x.shape[1] > 1: v[:, 1:] = (x[:, 1:] - x[:, :-1]) / dt_tensor[:, 1:]
    if x.shape[1] > 2: a[:, 2:] = (v[:, 2:] - v[:, 1:-1]) / dt_tensor[:, 2:]
    if x.shape[1] > 3: j[:, 3:] = (a[:, 3:] - a[:, 2:-1]) / dt_tensor[:, 3:]
    return v, a, j

def angular_velocity_from_rotations(R_body, dt):
    # R_body is Active World to Body (i.e. R(t)^T in usual parlance if R(t) is local-to-world)
    # The incremental rotation in the body frame is R_body(t) * R_body(t-1)^T
    # Actually, R_body maps World -> Body.
    B, T = R_body.shape[:2]
    omega_body = torch.zeros(B, T, 3, device=R_body.device)
    for t in range(1, T):
        # delta_R_body maps Body_{t-1} to Body_t
        delta_R_body = torch.matmul(R_body[:, t-1], R_body[:, t].transpose(1, 2))
        trace = delta_R_body[:, 0, 0] + delta_R_body[:, 1, 1] + delta_R_body[:, 2, 2]
        cos_theta = torch.clamp((trace - 1.0) / 2.0, -1.0, 1.0)
        theta = torch.acos(cos_theta)
        
        rx = delta_R_body[:, 2, 1] - delta_R_body[:, 1, 2]
        ry = delta_R_body[:, 0, 2] - delta_R_body[:, 2, 0]
        rz = delta_R_body[:, 1, 0] - delta_R_body[:, 0, 1]
        axis = torch.stack([rx, ry, rz], dim=1)
        
        # Avoid division by zero
        sin_theta = torch.sin(theta).unsqueeze(1) + 1e-8
        axis = axis / (2.0 * sin_theta)
        
        omega_body[:, t] = axis * (theta.unsqueeze(1) / dt[:, t])
    return omega_body

def construct_representation(c_world, pipeline, fps_tensor):
    B, T = c_world.shape[:2]
    dt = (1.0 / fps_tensor).view(B, 1, 1).expand(B, T, 1)
    
    mid_hip = (c_world[:, :, 11, :] + c_world[:, :, 12, :]) / 2.0
    mid_shoulder = (c_world[:, :, 5, :] + c_world[:, :, 6, :]) / 2.0
    torso_length = torch.norm(mid_shoulder - mid_hip, dim=2, keepdim=True).unsqueeze(2)
    s_recording = torch.mean(torso_length, dim=1, keepdim=True).expand(-1, T, -1, -1)
    
    right = c_world[:, :, 12, :] - c_world[:, :, 11, :]
    right = right / (torch.norm(right, dim=2, keepdim=True) + 1e-8)
    up = mid_shoulder - mid_hip
    up = up / (torch.norm(up, dim=2, keepdim=True) + 1e-8)
    forward = torch.cross(right, up, dim=2)
    forward = forward / (torch.norm(forward, dim=2, keepdim=True) + 1e-8)
    right_ortho = torch.cross(up, forward, dim=2)
    right_ortho = right_ortho / (torch.norm(right_ortho, dim=2, keepdim=True) + 1e-8)
    
    # R is local-to-world active
    R = torch.stack([right_ortho, up, forward], dim=3)
    # R_body is world-to-local active
    R_body = R.transpose(2, 3) 
    
    q = c_world - mid_hip.unsqueeze(2)
    
    # P0: World Derivative
    if pipeline == 'P0':
        v, a, j = _compute_derivatives(c_world.reshape(B, T, -1), dt)
        return {'pos': c_world.reshape(B, T, -1), 'vel': v, 'acc': a, 'jerk': j}
        
    # P1: Current V5 (Canonicalize first)
    if pipeline == 'P1':
        c = q / (torso_length + 1e-8)
        c_local = torch.einsum('btdi,btjd->btji', R_body, c)
        c_flat = c_local.reshape(B, T, -1)
        v, a, j = _compute_derivatives(c_flat, dt)
        return {'pos': c_flat, 'vel': v, 'acc': a, 'jerk': j}
        
    # P2: Transform World Derivatives (Root-relative)
    if pipeline == 'P2':
        c = q / (torso_length + 1e-8)
        c_local = torch.einsum('btdi,btjd->btji', R_body, c)
        c_flat = c_local.reshape(B, T, -1)
        
        # Derivatives of root-relative world positions
        v_w, a_w, j_w = _compute_derivatives(q.reshape(B, T, -1), dt)
        
        def transform(d_w):
            d = d_w.reshape(B, T, 17, 3) / (torso_length + 1e-8)
            return torch.einsum('btdi,btjd->btji', R_body, d).reshape(B, T, -1)
            
        return {'pos': c_flat, 'vel': transform(v_w), 'acc': transform(a_w), 'jerk': transform(j_w)}
        
    # P3: Constant-Recording Scale
    if pipeline == 'P3':
        c = q / (s_recording + 1e-8)
        c_local = torch.einsum('btdi,btjd->btji', R_body, c)
        c_flat = c_local.reshape(B, T, -1)
        
        v_w, a_w, j_w = _compute_derivatives(q.reshape(B, T, -1), dt)
        
        def transform(d_w):
            d = d_w.reshape(B, T, 17, 3) / (s_recording + 1e-8)
            return torch.einsum('btdi,btjd->btji', R_body, d).reshape(B, T, -1)
            
        return {'pos': c_flat, 'vel': transform(v_w), 'acc': transform(a_w), 'jerk': transform(j_w)}
        
    # P4: Angular-velocity compensated
    if pipeline == 'P4':
        c = q / (torso_length + 1e-8)
        c_local = torch.einsum('btdi,btjd->btji', R_body, c)
        
        omega_body = angular_velocity_from_rotations(R_body, dt)
        
        c_flat = c_local.reshape(B, T, -1)
        v_P1, a_P1, j_P1 = _compute_derivatives(c_flat, dt)
        
        v_P4 = v_P1.clone()
        a_P4 = torch.zeros_like(v_P1)
        j_P4 = torch.zeros_like(v_P1)
        
        for t in range(1, T):
            omega_t = omega_body[:, t].unsqueeze(1) # [B, 1, 3]
            c_t = c_local[:, t] # [B, 17, 3]
            
            # v_P4 = v_P1 + omega x c
            correction_v = torch.cross(omega_t.expand(-1, 17, -1), c_t, dim=2)
            v_P4[:, t] = v_P1[:, t] + correction_v.reshape(B, -1)
            
        for t in range(2, T):
            # a_P4 = dv_P4/dt + omega x v_P4
            omega_t = omega_body[:, t].unsqueeze(1)
            v_P4_t = v_P4[:, t].reshape(B, 17, 3)
            dv4_dt = (v_P4[:, t] - v_P4[:, t-1]) / dt[:, t]
            correction_a = torch.cross(omega_t.expand(-1, 17, -1), v_P4_t, dim=2)
            a_P4[:, t] = dv4_dt + correction_a.reshape(B, -1)
            
        for t in range(3, T):
            # j_P4 = da_P4/dt + omega x a_P4
            omega_t = omega_body[:, t].unsqueeze(1)
            a_P4_t = a_P4[:, t].reshape(B, 17, 3)
            da4_dt = (a_P4[:, t] - a_P4[:, t-1]) / dt[:, t]
            correction_j = torch.cross(omega_t.expand(-1, 17, -1), a_P4_t, dim=2)
            j_P4[:, t] = da4_dt + correction_j.reshape(B, -1)
            
        return {'pos': c_flat, 'vel': v_P4, 'acc': a_P4, 'jerk': j_P4}

def extract_all_pipelines(loader):
    data = {f"P{i}": [] for i in range(5)}
    Y_phase, seq_ids, subs = [], [], []
    
    for batch in loader:
        rp = batch['rep_windows']
        rt = batch['rep_target'].numpy()
        rm = batch['rep_mask'].numpy()
        srcs = batch['source_list']
        b_seqs = batch['seq_indices'].numpy()
        b_subs = batch['subject_id_list']
        b_seq_ids = batch['seq_id_list']
        
        fps_list = []
        for i in range(rp.shape[0]):
            src = srcs[b_seqs[i]]
            fps_list.append(50.0 if src == 'fit3d' else 30.0)
        fps_tensor = torch.tensor(fps_list, dtype=torch.float32)
        
        with torch.no_grad():
            batch_reps = {}
            for i in range(5):
                batch_reps[f"P{i}"] = construct_representation(rp, f"P{i}", fps_tensor)
        
        for i in range(rp.shape[0]):
            valid_idx = rm[i] > 0
            if not np.any(valid_idx): continue
            
            valid_phase = rt[i][valid_idx]
            Y_phase.append(valid_phase)
            seq_ids.append(np.full(valid_phase.shape[0], b_seq_ids[b_seqs[i]]))
            subs.append(np.full(valid_phase.shape[0], b_subs[b_seqs[i]]))
            
            for j in range(5):
                d_key = f"P{j}"
                feat_dict = batch_reps[d_key]
                data[d_key].append({
                    'pos': feat_dict['pos'][i][valid_idx].numpy(),
                    'vel': feat_dict['vel'][i][valid_idx].numpy(),
                    'acc': feat_dict['acc'][i][valid_idx].numpy(),
                    'jerk': feat_dict['jerk'][i][valid_idx].numpy()
                })
                
    final_data = {}
    for j in range(5):
        d_key = f"P{j}"
        final_data[d_key] = {
            'pos': np.concatenate([x['pos'] for x in data[d_key]]),
            'vel': np.concatenate([x['vel'] for x in data[d_key]]),
            'acc': np.concatenate([x['acc'] for x in data[d_key]]),
            'jerk': np.concatenate([x['jerk'] for x in data[d_key]]),
        }
        
    return {
        'Y': np.concatenate(Y_phase),
        'seqs': np.concatenate(seq_ids),
        'subs': np.concatenate(subs),
        'features': final_data
    }

def fair_ridge_evaluator(X_tr, Y_tr, subs_tr, X_va, Y_va, subs_va, seqs_va):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    
    unique_tr_subs = np.unique(subs_tr)
    best_alpha = 1.0
    best_score = -1.0
    
    alphas = [0.1, 1.0, 10.0]
    val_sub_idx = unique_tr_subs[:len(unique_tr_subs)//5]
    mask_cv_va = np.isin(subs_tr, val_sub_idx)
    mask_cv_tr = ~mask_cv_va
    
    if np.sum(mask_cv_tr) > 0 and np.sum(mask_cv_va) > 0:
        for a in alphas:
            r = Ridge(alpha=a)
            r.fit(X_tr_s[mask_cv_tr], Y_tr[mask_cv_tr])
            p = r.predict(X_tr_s[mask_cv_va])
            score, _ = scipy.stats.pearsonr(p, Y_tr[mask_cv_va])
            if score > best_score:
                best_score = score
                best_alpha = a
                
    reg = Ridge(alpha=best_alpha)
    reg.fit(X_tr_s, Y_tr)
    P_va = reg.predict(X_va_s)
    
    pooled_r, _ = scipy.stats.pearsonr(P_va, Y_va)
    mae = np.mean(np.abs(P_va - Y_va))
    
    unique_seqs = np.unique(seqs_va)
    r_withins = []
    for seq in unique_seqs:
        m = (seqs_va == seq)
        if np.sum(m) > 5 and np.var(P_va[m]) > 0 and np.var(Y_va[m]) > 0:
            r, _ = scipy.stats.pearsonr(P_va[m], Y_va[m])
            if not np.isnan(r):
                r_withins.append(r)
    
    unique_subs_va = np.unique(subs_va)
    sub_metrics = {}
    for sub in unique_subs_va:
        m = (subs_va == sub)
        if np.sum(m) > 5 and np.var(P_va[m]) > 0 and np.var(Y_va[m]) > 0:
            r, _ = scipy.stats.pearsonr(P_va[m], Y_va[m])
            sub_metrics[sub] = {'pearson': r}
            
    return {
        'pooled_r': pooled_r,
        'within_r': np.mean(r_withins) if r_withins else 0.0,
        'within_median': np.median(r_withins) if r_withins else 0.0,
        'mae': mae,
        'pred_mean': np.mean(P_va),
        'pred_std': np.std(P_va),
        'alpha': best_alpha,
        'sub_metrics': sub_metrics,
        'num_recs': len(r_withins),
        'num_subs': len(sub_metrics)
    }

def main():
    os.makedirs('artifacts/phase22a1', exist_ok=True)
    
    print("Loading datasets...")
    train_loader, val_loader, test_loader = create_unified_dataloaders()
    
    print("Extracting P0-P4 representation pipelines...")
    tr_data = extract_all_pipelines(train_loader)
    va_data = extract_all_pipelines(val_loader)
    
    print("Running Part 5 & 6: Feature Group Isolation & Fair Ridge...")
    results = []
    
    for i in range(5):
        d_key = f"P{i}"
        print(f"Evaluating {d_key}...")
        
        feature_sets = [
            ('G0', ['pos']),
            ('G1', ['pos', 'vel']),
            ('G2', ['pos', 'vel', 'acc']),
            ('G3', ['pos', 'vel', 'acc', 'jerk'])
        ]
        
        for f_name, f_keys in feature_sets:
            X_tr = np.concatenate([tr_data['features'][d_key][k] for k in f_keys], axis=1)
            X_va = np.concatenate([va_data['features'][d_key][k] for k in f_keys], axis=1)
            
            res = fair_ridge_evaluator(X_tr, tr_data['Y'], tr_data['subs'], X_va, va_data['Y'], va_data['subs'], va_data['seqs'])
            
            results.append({
                'variant': d_key,
                'feature_group': f_name,
                'dimension': X_tr.shape[1],
                'pooled_pearson': res['pooled_r'],
                'mean_within_r': res['within_r'],
                'median_within_r': res['within_median'],
                'mae': res['mae'],
                'prediction_mean': res['pred_mean'],
                'prediction_std': res['pred_std'],
                'target_std': np.std(va_data['Y']),
                'num_recs': res['num_recs'],
                'num_subs': res['num_subs']
            })
            
    save_csv('artifacts/phase22a1/fair_ridge_results.csv', results)
    
    print("Running Part 7: Direct Numerical Consistency Test...")
    cons_results = []
    for comp in ['vel', 'acc', 'jerk']:
        for pair in [('P1', 'P2'), ('P2', 'P3'), ('P2', 'P4')]:
            a_name, b_name = pair
            d_a = va_data['features'][a_name][comp]
            d_b = va_data['features'][b_name][comp]
            
            diff = np.linalg.norm(d_a - d_b, axis=1)
            
            cons_results.append({
                'derivative_order': comp,
                'comparison': f"{a_name}-{b_name}",
                'mean_norm': np.mean(diff),
                'median_norm': np.median(diff),
                'p95_norm': np.percentile(diff, 95),
                'p99_norm': np.percentile(diff, 99),
                'max_norm': np.max(diff)
            })
    save_csv('artifacts/phase22a1/derivative_consistency.csv', cons_results)

    print("Phase 22A.1 CPU Evaluator Complete.")

if __name__ == '__main__':
    main()
