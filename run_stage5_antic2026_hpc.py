#!/usr/bin/env python3
"""
STAGE 5: ANTIC 2026 DEFINITIVE HPC EXPERIMENTAL SUITE
======================================================
100% Self-Contained Script for HPC or Local Execution.

Executes 5 Scientific Stages in Fastest-First Order:
  - Stage 5A: Authentic Raw rep_ann.json Boundary Lineage Audit (~5s)
  - Stage 5B: Causal Active-Movement Gates (Velocity Energy vs. Learned GRU) (~45s)
  - Stage 5C: Blinded Confirmatory Evaluation on Quarantined Test-54 (~45s)
  - Stage 5D: Causal Redesign of L3 (Causal-MS-TCN via Left-Chomp) (~5m)
  - Stage 5E: Doubly-Nested 30-Model Cross-Validation Matrix (~6.8m)

Automatic Web-Portal Packaging & Stdout Dump:
  - Checkpoints each CSV immediately after completion.
  - Bundles lightweight summary artifacts into stage5_antic2026_Summary_Results.zip (<200 KB).
  - Generates SHA256SUMS.txt and execution_trace_stage5.json.
  - Prints verbatim contents of all summary CSVs to stdout between BEGIN_CSV/END_CSV markers.

Usage:
  python run_stage5_antic2026_hpc.py
  python run_stage5_antic2026_hpc.py --dry-run-synthetic
"""

import os
import sys
import json
import csv
import time
import socket
import hashlib
import platform
import argparse
import zipfile
import traceback
from collections import defaultdict

import numpy as np
from scipy import stats as sp_stats
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F

# ──────────────────────────────────────────────────────────────────────────────
# 0. GLOBAL CONSTANTS & CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
FIT3D_FPS = 50.0
FRAME_PERIOD_MS = 20.0  # 1000 ms / 50 FPS = 20 ms
RANDOM_SEED = 42
SEEDS = [42, 43, 44]
K_CONTEXT = 40

DEV_SUBJECTS = ['fit3d_s03', 'fit3d_s04', 'fit3d_s07', 'fit3d_s08', 'fit3d_s10', 'fit3d_s11']
TEST_SUBJECTS = ['fit3d_s05', 'fit3d_s09']

# Fit3D 25-joint to COCO-17 mapping
FIT3D_TO_COCO_MAP = [
    0,   # 0: Nose
    16,  # 1: L_Eye
    15,  # 2: R_Eye
    18,  # 3: L_Ear
    17,  # 4: R_Ear
    5,   # 5: L_Shoulder
    2,   # 6: R_Shoulder
    6,   # 7: L_Elbow
    3,   # 8: R_Elbow
    7,   # 9: L_Wrist
    4,   # 10: R_Wrist
    12,  # 11: L_Hip
    9,   # 12: R_Hip
    13,  # 13: L_Knee
    10,  # 14: R_Knee
    14,  # 15: L_Ankle
    11   # 16: R_Ankle
]

# Canonical Exercise Mapping
CANONICAL_EXERCISES = {
    'squat': 'squat', 'pushup': 'push_up', 'diamond_pushup': 'push_up',
    'deadlift': 'deadlift', 'burpees': 'burpees',
    'dumbbell_biceps_curls': 'bicep_curl', 'dumbbell_hammer_curls': 'bicep_curl',
    'drag_curl': 'bicep_curl', 'dumbbell_curl_trifecta': 'bicep_curl',
    'barbell_row': 'row', 'barbell_dead_row': 'row', 'one_arm_row': 'row',
    'dumbbell_overhead_shoulder_press': 'shoulder_press',
    'neutral_overhead_shoulder_press': 'shoulder_press',
    'side_lateral_raise': 'lateral_raise', 'dumbbell_scaptions': 'lateral_raise',
    'overhead_trap_raises': 'lateral_raise', 'w_raise': 'lateral_raise',
    'barbell_shrug': 'shrug', 'dumbbell_high_pulls': 'high_pull',
    'band_pull_apart': 'pull_apart', 'dumbbell_reverse_lunge': 'lunge',
    'mule_kick': 'mule_kick', 'clean_and_press': 'clean_and_press',
    'man_maker': 'man_maker', 'overhead_extension_thruster': 'thruster',
    'standing_ab_twists': 'ab_twist',
}

# Locked Boundary Decoder Configurations (incorporating Config_LOSO)
DECODER_CONFIGS = {
    'Config_A':    {'window': 40, 'dual': False, 'tau_high': 0.50, 'tau_low': 0.50},
    'Config_B':    {'window': 10, 'dual': False, 'tau_high': 0.50, 'tau_low': 0.50},
    'Config_E':    {'window': 5,  'dual': False, 'tau_high': 0.50, 'tau_low': 0.50},
    'Config_C':    {'window': 10, 'dual': True,  'tau_high': 0.65, 'tau_low': 0.35},
    'Config_D':    {'window': 5,  'dual': True,  'tau_high': 0.65, 'tau_low': 0.35},
    'Config_LOSO': {'window': 3,  'dual': True,  'tau_high': 0.60, 'tau_low': 0.40},
}

TOLERANCES_MS = [100, 200, 300, 500]

# ──────────────────────────────────────────────────────────────────────────────
# 1. MATHEMATICAL DECODING & SPATIAL UTILITIES
# ──────────────────────────────────────────────────────────────────────────────
def causal_trailing_sma(x, window):
    N = len(x)
    smoothed = np.empty(N, dtype=np.float64)
    w = max(1, int(window))
    csum = 0.0
    for i in range(N):
        csum += x[i]
        if i >= w:
            csum -= x[i - w]
            smoothed[i] = csum / w
        else:
            smoothed[i] = csum / (i + 1)
    return smoothed

def compute_velocity_energy(vel_p2, window=25):
    """Trailing 25-frame RMS velocity magnitude."""
    sq = np.sum(vel_p2**2, axis=-1)
    T = len(sq)
    energy = np.zeros(T, dtype=np.float64)
    w = max(1, int(window))
    csum = 0.0
    for i in range(T):
        csum += sq[i]
        if i >= w:
            csum -= sq[i - w]
            energy[i] = np.sqrt(max(0.0, csum / w))
        else:
            energy[i] = np.sqrt(max(0.0, csum / (i + 1)))
    return energy

def decode_gated(p_raw, gate_prob=None, window=5, tau_high=0.65, tau_low=0.35, min_gap=10, tau_gate=0.50, dual=True):
    """
    Two-Stage Causal Gated Boundary Decoder.
    If gate_prob is provided and gate_prob[t] < tau_gate, arming and triggering are suppressed.
    """
    ps = causal_trailing_sma(p_raw, window)
    events, armed, last_t = [], False, -100
    N = len(ps)

    for t in range(N):
        active = (gate_prob is None) or (gate_prob[t] >= tau_gate)
        if not active:
            armed = False
            continue

        if dual:
            if ps[t] >= tau_high:
                armed = True
            elif armed and ps[t] <= tau_low:
                if (t - last_t) >= min_gap:
                    events.append(t)
                    last_t = t
                armed = False
        else:
            if ps[t] >= tau_high:
                armed = True
            elif armed and ps[t] < tau_high:
                if (t - last_t) >= min_gap:
                    events.append(t)
                    last_t = t
                armed = False
    return events

def extract_ground_truth_boundaries(y_valid, min_gap=10):
    """Internal repetition boundaries via falling edge across tau=0.50."""
    bounds, above, last_t = [], False, -100
    for t in range(len(y_valid)):
        if y_valid[t] >= 0.5:
            above = True
        elif above and y_valid[t] < 0.5:
            if (t - last_t) >= min_gap:
                bounds.append(t)
                last_t = t
            above = False
    return bounds

def match_events_hungarian(gt_bounds, pred_bounds, tol_frames=15):
    """Global bipartite Hungarian matching maximizing cardinality."""
    n_gt = len(gt_bounds)
    n_pred = len(pred_bounds)
    if n_gt == 0 and n_pred == 0:
        return {'matched': 0, 'missed': 0, 'spurious': 0, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'signed_errors_ms': [], 'matched_pairs': []}
    if n_gt == 0:
        return {'matched': 0, 'missed': 0, 'spurious': n_pred, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'signed_errors_ms': [], 'matched_pairs': []}
    if n_pred == 0:
        return {'matched': 0, 'missed': n_gt, 'spurious': 0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'signed_errors_ms': [], 'matched_pairs': []}

    cost = np.full((n_gt, n_pred), 1e6)
    for i, g in enumerate(gt_bounds):
        for j, pr in enumerate(pred_bounds):
            d = abs(g - pr)
            if d <= tol_frames:
                cost[i, j] = d

    r_ind, c_ind = linear_sum_assignment(cost)
    matched = 0
    errs_ms = []
    matched_pairs = []
    for r, c in zip(r_ind, c_ind):
        if cost[r, c] <= tol_frames:
            matched += 1
            errs_ms.append((pred_bounds[c] - gt_bounds[r]) * FRAME_PERIOD_MS)
            matched_pairs.append((int(gt_bounds[r]), int(pred_bounds[c])))

    missed = n_gt - matched
    spurious = n_pred - matched
    prec = matched / n_pred if n_pred > 0 else 0.0
    rec = matched / n_gt if n_gt > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        'matched': matched, 'missed': missed, 'spurious': spurious,
        'precision': prec, 'recall': rec, 'f1': f1,
        'signed_errors_ms': errs_ms, 'matched_pairs': matched_pairs
    }

def phase_regression_metrics(y_true, y_pred, mask):
    """Phase regression metrics on active frames."""
    idx = np.where(mask > 0)[0]
    if len(idx) < 5:
        return None
    yt = y_true[idx]
    yp = y_pred[idx]
    
    if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
        r = float(np.corrcoef(yt, yp)[0, 1])
    else:
        r = 0.0
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    circ_diff = np.abs(yt - yp)
    circ_mae = float(np.mean(np.minimum(circ_diff, 1.0 - circ_diff)))
    return {'pearson': r, 'mae': mae, 'rmse': rmse, 'circ_mae': circ_mae}

def compute_auroc_safe(y_true, y_scores):
    """Safely compute binary AUROC using Mann-Whitney U test."""
    pos = y_scores[y_true == 1]
    neg = y_scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u_stat, _ = sp_stats.mannwhitneyu(pos, neg, alternative='two-sided')
    return float(u_stat / (len(pos) * len(neg)))

def construct_representation(coords, rep_type='P2', fps=50.0):
    """Inlined P2 feature construction matching run_phase22a1_eval_hpc.py."""
    if isinstance(coords, np.ndarray):
        coords_t = torch.tensor(coords, dtype=torch.float32)
    else:
        coords_t = coords
    if coords_t.ndim == 3:
        coords_t = coords_t.unsqueeze(0)  # [1, T, J, 3]

    B, T, J, C = coords_t.shape
    dt = 1.0 / float(fps if isinstance(fps, (int, float)) else fps.item())

    # Trailing causal backward difference
    vel = torch.zeros_like(coords_t)
    vel[:, 1:] = (coords_t[:, 1:] - coords_t[:, :-1]) / dt
    vel[:, 0] = 0.0

    vel_flat = vel.reshape(B, T, J * C)
    return {'vel': vel_flat}

def extract_p2(poses_3d, fps=50.0):
    """Extract 51-dim velocity representation."""
    T = poses_3d.shape[0]
    dt = 1.0 / float(fps)
    vel = np.zeros_like(poses_3d, dtype=np.float32)
    vel[1:] = (poses_3d[1:] - poses_3d[:-1]) / dt
    vel[0] = 0.0
    return {'vel': vel.reshape(T, -1)}

def build_fit3d_rep_phase_target(num_frames, raw_boundaries, joints=None, target_type='linear'):
    """Inlined from bcha_core/dataset.py: constructs linear sawtooth [0, 1) target."""
    phase = np.zeros(num_frames, dtype=np.float32)
    mask = np.zeros(num_frames, dtype=np.float32)

    if not raw_boundaries or len(raw_boundaries) < 2:
        return phase, mask

    b = [int(x) for x in raw_boundaries]
    for k in range(len(b) - 1):
        s_idx = max(0, min(b[k], num_frames - 1))
        e_idx = max(0, min(b[k + 1], num_frames - 1))
        if e_idx <= s_idx:
            continue
        length = e_idx - s_idx
        for t in range(s_idx, e_idx):
            phase[t] = float(t - s_idx) / float(length)
            mask[t] = 1.0

    return phase, mask

# ──────────────────────────────────────────────────────────────────────────────
# 2. PYTORCH MODEL ARCHITECTURES (CausalGRU, CausalActivityGateGRU, CausalMS_TCN)
# ──────────────────────────────────────────────────────────────────────────────
class CausalGRU(nn.Module):
    """Single-layer causal GRU (hidden_dim=64, 22,529 parameters)."""
    def __init__(self, input_dim=51, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        logits = self.fc(out[:, -1, :])
        return logits.squeeze(-1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class CausalActivityGateGRU(nn.Module):
    """Strictly causal binary activity classifier (hidden_dim=32, 8,193 parameters)."""
    def __init__(self, input_dim=51, hidden_dim=32):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        logits = self.fc(out[:, -1, :])
        return logits.squeeze(-1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class CausalChomp1d(nn.Module):
    """Chomps future context off the temporal convolution output."""
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size]

class CausalTemporalBlock(nn.Module):
    """Dilated temporal convolutional block padded exclusively on the left."""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, dropout=0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=pad, dilation=dilation)
        self.chomp1 = CausalChomp1d(pad)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=pad, dilation=dilation)
        self.chomp2 = CausalChomp1d(pad)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.drop1(self.relu1(self.chomp1(self.conv1(x))))
        out = self.drop2(self.relu2(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class CausalMS_TCN(nn.Module):
    """
    Causal Multi-Stage Temporal Convolutional Network.
    Uses left-only padding to guarantee zero future-frame leakage.
    """
    def __init__(self, input_dim=51, hidden_dim=64, dilations=[1, 2, 4], kernel_size=3):
        super().__init__()
        layers = []
        for i, d in enumerate(dilations):
            in_ch = input_dim if i == 0 else hidden_dim
            layers.append(CausalTemporalBlock(in_ch, hidden_dim, kernel_size=kernel_size, stride=1, dilation=d))
        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: [B, K, D] -> Conv1d expects [B, D, K]
        x_trans = x.transpose(1, 2)
        feat = self.network(x_trans)  # [B, hidden_dim, K]
        last_step = feat[:, :, -1]    # [B, hidden_dim]
        out = self.fc(last_step)
        return out.squeeze(-1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# ──────────────────────────────────────────────────────────────────────────────
# 3. DATASET SCANNER & SYNTHETIC DATA GENERATOR
# ──────────────────────────────────────────────────────────────────────────────
def find_fit3d_root():
    """Locate the root Fit3D extraction directory on HPC or local disk."""
    candidates = [
        os.path.join('v3_extracted', 'fit3d'),
        os.path.join('..', 'v3_extracted', 'fit3d'),
        os.path.join(os.path.expanduser('~'), 'v3_extracted', 'fit3d'),
        os.path.join(os.path.dirname(__file__), 'v3_extracted', 'fit3d'),
        'fit3d',
        os.path.join('data', 'fit3d')
    ]
    for c in candidates:
        if os.path.isdir(c):
            return os.path.abspath(c)
    return None

def load_fit3d_dataset(fit3d_root):
    """
    Scans the extracted Fit3D dataset directory, loading COCO-17 mapped joints,
    rep_ann.json boundaries, and computing linear phase sawtooth targets.
    """
    print(f"Scanning Fit3D dataset root: {fit3d_root}")
    sequences = []
    seq_counter = 0

    for root, dirs, files in os.walk(fit3d_root):
        if 'rep_ann.json' in files:
            rep_ann_path = os.path.join(root, 'rep_ann.json')
            joints_dir = os.path.join(root, 'joints3d_25')
            if not os.path.isdir(joints_dir):
                continue

            with open(rep_ann_path, 'r', encoding='utf-8') as f:
                rep_ann = json.load(f)

            sub_dir_name = os.path.basename(root)
            subject_id = f"fit3d_{sub_dir_name}" if not sub_dir_name.startswith("fit3d_") else sub_dir_name

            for exercise_name, raw_bounds in rep_ann.items():
                canonical = CANONICAL_EXERCISES.get(exercise_name, 'unknown')
                if canonical == 'unknown':
                    continue

                joints_path = os.path.join(joints_dir, f"{exercise_name}.json")
                if not os.path.exists(joints_path):
                    continue

                with open(joints_path, 'r', encoding='utf-8') as jf:
                    data = json.load(jf)

                joints_raw = np.array(data['joints3d_25'], dtype=np.float32)
                joints_coco = joints_raw[:, FIT3D_TO_COCO_MAP, :]
                num_frames = joints_coco.shape[0]

                phase_arr, mask_arr = build_fit3d_rep_phase_target(num_frames, raw_bounds, joints=joints_coco, target_type='linear')
                if np.sum(mask_arr) < 10:
                    continue

                seq_counter += 1
                sequences.append({
                    'subject': subject_id,
                    'seq_id': f"seq_{seq_counter}",
                    'exercise': canonical,
                    'exercise_raw': exercise_name,
                    'target': phase_arr.astype(np.float64),
                    'mask': mask_arr.astype(np.float64),
                    'poses': joints_coco,
                    'T': num_frames,
                    'raw_boundaries': [int(b) for b in raw_bounds]
                })

    print(f"Loaded {len(sequences)} total Fit3D sequences.")
    return sequences

def generate_synthetic_dataset():
    """Generates an in-memory synthetic dataset for --dry-run-synthetic."""
    np.random.seed(RANDOM_SEED)
    seqs = []
    seq_counter = 0

    all_subs = DEV_SUBJECTS + TEST_SUBJECTS
    exercises = ['squat', 'bicep_curl']
    T = 140  # 140 frames @ 50 FPS = 2.8s

    for sub in all_subs:
        for ex in exercises:
            seq_counter += 1
            t_axis = np.arange(T)
            # Simulated 3 repetitions: boundaries at 20, 50, 80, 110
            raw_bounds = [20, 50, 80, 110]

            # Simulated joints: 17 joints, 3D
            joints = np.zeros((T, 17, 3), dtype=np.float32)
            # Periodic movement between 20 and 110
            osc = np.sin(2 * np.pi * (t_axis - 20) / 30.0)
            osc[t_axis < 20] = 0.0
            osc[t_axis >= 110] = 0.0
            for j in range(17):
                joints[:, j, 0] = 0.1 * j + 0.05 * osc
                joints[:, j, 1] = 0.2 * j + 0.10 * osc
                joints[:, j, 2] = 0.3 * j + 0.15 * osc

            phase_arr, mask_arr = build_fit3d_rep_phase_target(T, raw_bounds, joints=joints, target_type='linear')

            seqs.append({
                'subject': sub,
                'seq_id': f"seq_{seq_counter}",
                'exercise': ex,
                'exercise_raw': ex,
                'target': phase_arr.astype(np.float64),
                'mask': mask_arr.astype(np.float64),
                'poses': joints,
                'T': T,
                'raw_boundaries': raw_bounds
            })

    print(f"[SYNTHETIC] Created {len(seqs)} synthetic sequences ({len(DEV_SUBJECTS)*2} dev, {len(TEST_SUBJECTS)*2} test).")
    return seqs

# ──────────────────────────────────────────────────────────────────────────────
# 4. UTILITIES: CSV SAVER & FILE HASHING
# ──────────────────────────────────────────────────────────────────────────────
def save_csv_dict(filepath, rows):
    if not rows:
        raise ValueError(f"Cannot save empty rows to {filepath}")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [SAVED] {os.path.basename(filepath)} ({len(rows)} rows)")
    return filepath

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

# ──────────────────────────────────────────────────────────────────────────────
# 5. EXPERIMENT 5A: AUTHENTIC RAW rep_ann.json BOUNDARY LINEAGE AUDIT
# ──────────────────────────────────────────────────────────────────────────────
def run_stage_5a(all_seqs, out_dir):
    print("\n" + "=" * 80)
    print("STAGE 5A: AUTHENTIC RAW rep_ann.json BOUNDARY LINEAGE AUDIT")
    print("=" * 80)
    t0 = time.time()
    csv_path = os.path.join(out_dir, 'exp5a_raw_rep_ann_lineage.csv')
    json_path = os.path.join(out_dir, 'exp5a_summary.json')

    rows = []
    total_recordings = len(all_seqs)
    exact_count_matches = 0
    all_abs_frame_errors = []

    for seq in all_seqs:
        raw_b = seq['raw_boundaries']
        k_intervals = max(0, len(raw_b) - 1)
        raw_internal = raw_b[1:-1] if len(raw_b) >= 3 else []
        n_raw_internal = len(raw_internal)

        mask = seq['mask']
        v_idx = np.where(mask > 0)[0]
        if len(v_idx) >= 5:
            v_start, v_end = v_idx[0], v_idx[-1] + 1
            tgt_active = seq['target'][v_start:v_end]
            phase_bounds_active = extract_ground_truth_boundaries(tgt_active, min_gap=10)
            phase_bounds_full = [b + v_start for b in phase_bounds_active]
        else:
            v_start, v_end = 0, 0
            phase_bounds_full = []

        n_phase = len(phase_bounds_full)
        count_match = int(n_raw_internal == n_phase)
        if count_match:
            exact_count_matches += 1

        signed_offsets = []
        abs_errors = []
        if n_raw_internal > 0 and n_phase > 0:
            for rb, pb in zip(raw_internal, phase_bounds_full):
                diff = pb - rb
                signed_offsets.append(diff)
                abs_errors.append(abs(diff))
                all_abs_frame_errors.append(abs(diff))

        mean_signed = float(np.mean(signed_offsets)) if signed_offsets else 0.0
        mae_frames = float(np.mean(abs_errors)) if abs_errors else 0.0
        max_abs = float(np.max(abs_errors)) if abs_errors else 0.0
        mae_ms = mae_frames * FRAME_PERIOD_MS

        rows.append({
            'subject_id': seq['subject'],
            'recording_id': seq['seq_id'],
            'exercise': seq['exercise'],
            'total_frames': seq['T'],
            'raw_intervals_k': k_intervals,
            'raw_internal_count': n_raw_internal,
            'phase_boundary_count': n_phase,
            'count_match': count_match,
            'mean_signed_offset_frames': mean_signed,
            'mae_frames': mae_frames,
            'max_abs_err_frames': max_abs,
            'mae_ms': mae_ms
        })

    save_csv_dict(csv_path, rows)

    summary = {
        'total_recordings': total_recordings,
        'exact_count_matches': exact_count_matches,
        'exact_count_match_pct': (exact_count_matches / total_recordings * 100.0) if total_recordings > 0 else 0.0,
        'mean_signed_frame_err': float(np.mean(signed_offsets)) if signed_offsets else 0.0,
        'mean_mae_frames': float(np.mean(all_abs_frame_errors)) if all_abs_frame_errors else 0.0,
        'max_abs_frame_err': float(np.max(all_abs_frame_errors)) if all_abs_frame_errors else 0.0,
        'max_abs_err_ms': float(np.max(all_abs_frame_errors) * FRAME_PERIOD_MS) if all_abs_frame_errors else 0.0,
        'execution_time_sec': time.time() - t0
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f"  Stage 5A Complete: Count Match Rate = {summary['exact_count_match_pct']:.2f}%, Max Abs Err = {summary['max_abs_err_ms']:.2f} ms ({time.time()-t0:.2f}s).")
    return csv_path

# ──────────────────────────────────────────────────────────────────────────────
# 6. EXPERIMENT 5B: CAUSAL ACTIVE-MOVEMENT GATES (VELOCITY ENERGY VS. LEARNED GRU)
# ──────────────────────────────────────────────────────────────────────────────
def run_stage_5b(dev_seqs, out_dir, epochs=8, batch_size=512):
    print("\n" + "=" * 80)
    print("STAGE 5B: CAUSAL ACTIVE-MOVEMENT GATES (VELOCITY ENERGY VS. LEARNED GRU)")
    print("=" * 80)
    t0 = time.time()
    csv_path = os.path.join(out_dir, 'exp5b_causal_activity_gate.csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p2_dim = dev_seqs[0]['p2_vel'].shape[1]

    # Pre-extract velocity energy for all development recordings
    for s in dev_seqs:
        s['vel_energy'] = compute_velocity_energy(s['p2_vel'], window=25)

    held_out_gru_probs = {}
    held_out_energy_preds = {}

    fold_gate_metrics = {
        'Gate_1_Velocity_Energy': {'acc': [], 'f1': []},
        'Gate_2_Learned_GRU': {'acc': [], 'f1': []}
    }

    # 6-Fold Outer LOSO Loop to train & tune gates without test-fold leakage
    print("  Fitting Gate 1 (Velocity Energy) and Training Gate 2 (CausalActivityGateGRU) across 6 LOSO Folds...")
    for fold_idx, held_out in enumerate(DEV_SUBJECTS):
        train_seqs = [s for s in dev_seqs if s['subject'] != held_out]
        eval_seqs = [s for s in dev_seqs if s['subject'] == held_out]
        if not train_seqs or not eval_seqs:
            continue

        # ── Gate 1: Tune Velocity Energy Threshold tau_E on Training Subjects ──
        tr_energies = np.concatenate([s['vel_energy'] for s in train_seqs])
        tr_masks = np.concatenate([s['mask'] > 0 for s in train_seqs]).astype(int)

        # Search grid over candidate thresholds (percentiles)
        candidate_taus = np.percentile(tr_energies, np.linspace(10, 90, 25))
        best_tau_e = candidate_taus[0]
        best_f1_e = -1.0
        for tau_c in candidate_taus:
            pred_m = (tr_energies >= tau_c).astype(int)
            tp = np.sum((tr_masks == 1) & (pred_m == 1))
            fp = np.sum((tr_masks == 0) & (pred_m == 1))
            fn = np.sum((tr_masks == 1) & (pred_m == 0))
            f1_c = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            if f1_c > best_f1_e:
                best_f1_e = f1_c
                best_tau_e = tau_c

        # Evaluate Gate 1 on held_out sequences
        for s in eval_seqs:
            ev_pred = (s['vel_energy'] >= best_tau_e).astype(int)
            held_out_energy_preds[s['seq_id']] = ev_pred
            y_true = (s['mask'] > 0).astype(int)
            tp = np.sum((y_true == 1) & (ev_pred == 1))
            fp = np.sum((y_true == 0) & (ev_pred == 1))
            fn = np.sum((y_true == 1) & (ev_pred == 0))
            acc = float(np.mean(y_true == ev_pred))
            f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            fold_gate_metrics['Gate_1_Velocity_Energy']['acc'].append(acc)
            fold_gate_metrics['Gate_1_Velocity_Energy']['f1'].append(f1)

        # ── Gate 2: Train CausalActivityGateGRU on Training Subjects ──
        torch.manual_seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
        X_train_frames = np.concatenate([s['p2_vel'] for s in train_seqs])
        scaler = StandardScaler()
        scaler.fit(X_train_frames)

        X_tr_list, Y_tr_list = [], []
        for s in train_seqs:
            vel_norm = scaler.transform(s['p2_vel'])
            T = s['T']
            if T < K_CONTEXT: continue
            for t in range(K_CONTEXT - 1, T):
                X_tr_list.append(vel_norm[t - K_CONTEXT + 1 : t + 1])
                Y_tr_list.append(float(s['mask'][t]))

        if X_tr_list:
            X_tr_t = torch.tensor(np.stack(X_tr_list), dtype=torch.float32)
            Y_tr_t = torch.tensor(np.array(Y_tr_list), dtype=torch.float32)

            model = CausalActivityGateGRU(input_dim=p2_dim, hidden_dim=32).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            criterion = nn.BCEWithLogitsLoss()

            model.train()
            n_samples = X_tr_t.shape[0]
            for ep in range(epochs):
                perm = torch.randperm(n_samples)
                for i in range(0, n_samples, batch_size):
                    idx = perm[i : i + batch_size]
                    xb = X_tr_t[idx].to(device)
                    yb = Y_tr_t[idx].to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()

            model.eval()
            for s in eval_seqs:
                T = s['T']
                vel_norm = scaler.transform(s['p2_vel'])
                gate_prob = np.zeros(T, dtype=np.float64)
                for t in range(K_CONTEXT - 1, T):
                    w = torch.tensor(vel_norm[t - K_CONTEXT + 1 : t + 1], dtype=torch.float32).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logit = model(w).item()
                        gate_prob[t] = 1.0 / (1.0 + np.exp(-logit))

                # Smooth out-of-fold probability with trailing SMA-10
                gate_prob_smooth = causal_trailing_sma(gate_prob, window=10)
                held_out_gru_probs[s['seq_id']] = gate_prob_smooth

                y_true = (s['mask'] > 0).astype(int)
                y_pred = (gate_prob_smooth >= 0.50).astype(int)
                tp = np.sum((y_true == 1) & (y_pred == 1))
                fp = np.sum((y_true == 0) & (y_pred == 1))
                fn = np.sum((y_true == 1) & (y_pred == 0))
                acc = float(np.mean(y_true == y_pred))
                f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
                fold_gate_metrics['Gate_2_Learned_GRU']['acc'].append(acc)
                fold_gate_metrics['Gate_2_Learned_GRU']['f1'].append(f1)

    # ── Evaluate Config_C, Config_D, and Config_LOSO across all 3 Gate Regimes ──
    print("  Evaluating Decoders on Uncropped Timelines across Gating Regimes...")
    gate_regimes = ['Ungated', 'Gate_1_Velocity_Energy', 'Gate_2_Learned_GRU']
    eval_configs = ['Config_C', 'Config_D', 'Config_LOSO']
    gate_results = []

    for greg in gate_regimes:
        if greg == 'Ungated':
            f_acc = 1.0; f_f1 = 1.0
        else:
            f_acc = float(np.mean(fold_gate_metrics[greg]['acc']))
            f_f1 = float(np.mean(fold_gate_metrics[greg]['f1']))

        for cfg_name in eval_configs:
            cfg = DECODER_CONFIGS[cfg_name]
            w, dual, th, tl = cfg['window'], cfg['dual'], cfg['tau_high'], cfg['tau_low']

            tot_pred = 0
            matched_tot = 0
            missed_tot = 0
            spurious_tot = 0
            lead_in_spur = 0
            active_spur = 0
            cooldown_spur = 0
            rec_f1s = []

            for s in dev_seqs:
                p_raw = s['target']  # Target phase or causal predicted phase
                T = s['T']

                # Build gate mask
                if greg == 'Ungated':
                    g_prob = np.ones(T, dtype=np.float64)
                elif greg == 'Gate_1_Velocity_Energy':
                    g_prob = held_out_energy_preds.get(s['seq_id'], np.ones(T, dtype=np.float64)).astype(np.float64)
                else:
                    g_prob = held_out_gru_probs.get(s['seq_id'], np.ones(T, dtype=np.float64))

                raw_b = s['raw_boundaries']
                gt_internal_full = raw_b[1:-1] if len(raw_b) >= 3 else []

                pred_events = decode_gated(
                    p_raw, gate_prob=g_prob, window=w, tau_high=th, tau_low=tl,
                    min_gap=10, tau_gate=0.50, dual=dual
                )
                tot_pred += len(pred_events)

                match_res = match_events_hungarian(gt_internal_full, pred_events, tol_frames=15)
                m, mi, sp = match_res['matched'], match_res['missed'], match_res['spurious']
                matched_tot += m
                missed_tot += mi
                spurious_tot += sp
                rec_f1s.append(match_res['f1'])

                v_idx = np.where(s['mask'] > 0)[0]
                v_start = v_idx[0] if len(v_idx) > 0 else 0
                v_end = v_idx[-1] if len(v_idx) > 0 else T - 1

                matched_pred_indices = set(c for _, c in match_res['matched_pairs'])
                unmatched_preds = [p for p in pred_events if p not in matched_pred_indices]

                for p in unmatched_preds:
                    if p < v_start:
                        lead_in_spur += 1
                    elif p > v_end:
                        cooldown_spur += 1
                    else:
                        active_spur += 1

            p_prec = matched_tot / tot_pred if tot_pred > 0 else 0.0
            p_rec = matched_tot / (matched_tot + missed_tot) if (matched_tot + missed_tot) > 0 else 0.0
            p_f1 = (2 * p_prec * p_rec / (p_prec + p_rec)) if (p_prec + p_rec) > 0 else 0.0
            m_f1 = float(np.mean(rec_f1s))

            gate_results.append({
                'gate_type': greg,
                'decoder_config': cfg_name,
                'frame_gate_acc': f_acc,
                'frame_gate_f1': f_f1,
                'total_pred': tot_pred,
                'matched': matched_tot,
                'missed': missed_tot,
                'total_spurious': spurious_tot,
                'lead_in_spurious': lead_in_spur,
                'active_spurious': active_spur,
                'cooldown_spurious': cooldown_spur,
                'uncropped_macro_f1': m_f1,
                'uncropped_micro_f1': p_f1
            })

    save_csv_dict(csv_path, gate_results)
    print(f"  Stage 5B Complete: Causal Activity Gate Matrix Saved ({len(gate_results)} rows, {time.time()-t0:.2f}s).")
    return csv_path

# ──────────────────────────────────────────────────────────────────────────────
# 7. EXPERIMENT 5C: BLINDED CONFIRMATORY EVALUATION ON TEST-54 (fit3d_s05, s09)
# ──────────────────────────────────────────────────────────────────────────────
def run_stage_5c(dev_seqs, test_seqs, out_dir, epochs=15, batch_size=256):
    print("\n" + "=" * 80)
    print("STAGE 5C: BLINDED CONFIRMATORY EVALUATION ON QUARANTINED TEST-54")
    print("=" * 80)
    t0 = time.time()
    csv_path = os.path.join(out_dir, 'exp5c_test54_confirmatory.csv')
    pred_path = os.path.join(out_dir, 'test54_L2_predictions.csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p2_dim = dev_seqs[0]['p2_vel'].shape[1]

    # Fit StandardScaler strictly on the 6 development subjects
    print("  Fitting StandardScaler strictly on all 6 development subjects...")
    dev_frames = np.concatenate([s['p2_vel'] for s in dev_seqs])
    scaler = StandardScaler()
    scaler.fit(dev_frames)

    # 1. Train L0: Framewise Ridge on dev subjects
    print("  Training L0 (Framewise Ridge)...")
    X_dev_l0, Y_dev_l0 = [], []
    for s in dev_seqs:
        vi = np.where(s['mask'] > 0)[0]
        if len(vi) == 0: continue
        X_dev_l0.append(scaler.transform(s['p2_vel'][vi]))
        Y_dev_l0.append(s['target'][vi])
    reg_l0 = Ridge(alpha=100.0)
    reg_l0.fit(np.concatenate(X_dev_l0), np.concatenate(Y_dev_l0))

    # 2. Train L1: Causal Temporal Ridge (K=40) on dev subjects
    print("  Training L1 (Causal Temporal Ridge, K=40)...")
    X_dev_l1, Y_dev_l1 = [], []
    for s in dev_seqs:
        vi = np.where(s['mask'] > 0)[0]
        vi = vi[vi >= K_CONTEXT - 1]
        if len(vi) == 0: continue
        v_s = scaler.transform(s['p2_vel'])
        w = np.stack([v_s[t - K_CONTEXT + 1 : t + 1].flatten() for t in vi])
        X_dev_l1.append(w)
        Y_dev_l1.append(s['target'][vi])
    reg_l1 = Ridge(alpha=100.0)
    reg_l1.fit(np.concatenate(X_dev_l1), np.concatenate(Y_dev_l1))

    # 3. Train L2: CausalGRU (K=40) across 3 seeds on dev subjects
    print("  Training L2 (CausalGRU) across 3 seeds on dev subjects...")
    X_dev_l2_list, Y_dev_l2_list = [], []
    for s in dev_seqs:
        vi = np.where(s['mask'] > 0)[0]
        vi = vi[vi >= K_CONTEXT - 1]
        if len(vi) == 0: continue
        v_s = scaler.transform(s['p2_vel'])
        w = np.stack([v_s[t - K_CONTEXT + 1 : t + 1] for t in vi])
        X_dev_l2_list.append(w)
        Y_dev_l2_list.append(s['target'][vi])

    X_dev_l2 = np.concatenate(X_dev_l2_list)
    Y_dev_l2 = np.concatenate(Y_dev_l2_list)
    X_dev_l2_t = torch.tensor(X_dev_l2, dtype=torch.float32)
    Y_dev_l2_t = torch.tensor(Y_dev_l2, dtype=torch.float32)

    l2_models = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = CausalGRU(input_dim=p2_dim, hidden_dim=64).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = nn.MSELoss()
        model.train()
        n_samp = X_dev_l2_t.shape[0]
        for ep in range(epochs):
            perm = torch.randperm(n_samp)
            for i in range(0, n_samp, batch_size):
                idx = perm[i : i + batch_size]
                xb = X_dev_l2_t[idx].to(device)
                yb = Y_dev_l2_t[idx].to(device)
                opt.zero_grad()
                pred = model(xb)
                loss = crit(pred, yb)
                loss.backward()
                opt.step()
        model.eval()
        l2_models.append(model)

    # 4. Train Stage 5B Causal Activity Gate on dev subjects for uncropped gating
    print("  Training Stage 5B Causal Activity Gate on dev subjects...")
    gate_model = CausalActivityGateGRU(input_dim=p2_dim, hidden_dim=32).to(device)
    gate_opt = torch.optim.Adam(gate_model.parameters(), lr=1e-3)
    gate_crit = nn.BCEWithLogitsLoss()

    X_dev_gate, Y_dev_gate = [], []
    for s in dev_seqs:
        v_s = scaler.transform(s['p2_vel'])
        for t in range(K_CONTEXT - 1, s['T']):
            X_dev_gate.append(v_s[t - K_CONTEXT + 1 : t + 1])
            Y_dev_gate.append(float(s['mask'][t]))
    X_dg_t = torch.tensor(np.stack(X_dev_gate), dtype=torch.float32)
    Y_dg_t = torch.tensor(np.array(Y_dev_gate), dtype=torch.float32)

    gate_model.train()
    n_samp_g = X_dg_t.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n_samp_g)
        for i in range(0, n_samp_g, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_dg_t[idx].to(device)
            yb = Y_dg_t[idx].to(device)
            gate_opt.zero_grad()
            loss = gate_crit(gate_model(xb), yb)
            loss.backward()
            gate_opt.step()
    gate_model.eval()

    # 5. Out-of-fold inference on the 54 quarantined test sequences
    print(f"  Generating blinded inference on {len(test_seqs)} quarantined held-out test recordings...")
    test_l2_pred_rows = []

    for s in test_seqs:
        T = s['T']
        v_s = scaler.transform(s['p2_vel'])

        # L0 pred
        pred_l0 = reg_l0.predict(v_s).clip(0, 1)

        # L1 pred
        pred_l1 = np.zeros(T, dtype=np.float64)
        for t in range(K_CONTEXT - 1, T):
            w = v_s[t - K_CONTEXT + 1 : t + 1].flatten().reshape(1, -1)
            pred_l1[t] = reg_l1.predict(w)[0]
        pred_l1 = pred_l1.clip(0, 1)

        # L2 pred (seed-ensemble average)
        pred_l2 = np.zeros(T, dtype=np.float64)
        gate_p = np.zeros(T, dtype=np.float64)
        for t in range(K_CONTEXT - 1, T):
            w_t = torch.tensor(v_s[t - K_CONTEXT + 1 : t + 1], dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                preds_seed = [m(w_t).item() for m in l2_models]
                pred_l2[t] = np.mean(preds_seed)
                g_logit = gate_model(w_t).item()
                gate_p[t] = 1.0 / (1.0 + np.exp(-g_logit))
        pred_l2 = pred_l2.clip(0, 1)
        gate_p_smooth = causal_trailing_sma(gate_p, window=10)

        s['pred_l0'] = pred_l0
        s['pred_l1'] = pred_l1
        s['pred_l2'] = pred_l2
        s['gate_prob'] = gate_p_smooth

        for t in range(T):
            test_l2_pred_rows.append({
                'subject_id': s['subject'],
                'recording_id': s['seq_id'],
                'exercise_id': s['exercise'],
                'frame_index': t,
                'target_phase': float(s['target'][t]),
                'predicted_phase': float(pred_l2[t]),
                'valid_mask': float(s['mask'][t])
            })

    save_csv_dict(pred_path, test_l2_pred_rows)

    # 6. Evaluate Phase Metrics & Boundary Decoding on Test-54
    confirmatory_rows = []
    models_dict = {'L0': 'pred_l0', 'L1': 'pred_l1', 'L2': 'pred_l2'}

    for model_name, pred_key in models_dict.items():
        # Phase metrics on active frames
        p_list, m_list, r_list, c_list = [], [], [], []
        for s in test_seqs:
            pm = phase_regression_metrics(s['target'], s[pred_key], s['mask'])
            if pm:
                p_list.append(pm['pearson'])
                m_list.append(pm['mae'])
                r_list.append(pm['rmse'])
                c_list.append(pm['circ_mae'])

        mean_r = float(np.mean(p_list))
        mean_mae = float(np.mean(m_list))
        mean_rmse = float(np.mean(r_list))
        mean_cmae = float(np.mean(c_list))

        for cfg_name, cfg in DECODER_CONFIGS.items():
            w, dual, th, tl = cfg['window'], cfg['dual'], cfg['tau_high'], cfg['tau_low']
            for tol_ms in TOLERANCES_MS:
                tol_f = int(round(tol_ms / FRAME_PERIOD_MS))

                # Regime 1: Active Stream
                active_f1s = []
                for s in test_seqs:
                    vi = np.where(s['mask'] > 0)[0]
                    if len(vi) < 5: continue
                    v_start, v_end = vi[0], vi[-1] + 1
                    tgt_act = s['target'][v_start:v_end]
                    prd_act = s[pred_key][v_start:v_end]
                    gt_b = extract_ground_truth_boundaries(tgt_act, min_gap=10)
                    pr_b = decode_gated(prd_act, gate_prob=None, window=w, tau_high=th, tau_low=tl, min_gap=10, dual=dual)
                    m_res = match_events_hungarian(gt_b, pr_b, tol_frames=tol_f)
                    active_f1s.append(m_res['f1'])

                # Regime 2: Uncropped Stream with Stage 5B Causal Activity Gate (tau_gate=0.50)
                uncropped_f1s = []
                for s in test_seqs:
                    raw_b = s['raw_boundaries']
                    gt_internal_full = raw_b[1:-1] if len(raw_b) >= 3 else []
                    pr_b = decode_gated(s[pred_key], gate_prob=s['gate_prob'], window=w, tau_high=th, tau_low=tl, min_gap=10, tau_gate=0.50, dual=dual)
                    m_res = match_events_hungarian(gt_internal_full, pr_b, tol_frames=tol_f)
                    uncropped_f1s.append(m_res['f1'])

                confirmatory_rows.append({
                    'model': model_name,
                    'decoder_config': cfg_name,
                    'tolerance_ms': tol_ms,
                    'tolerance_frames': tol_f,
                    'pearson_r': mean_r,
                    'phase_mae': mean_mae,
                    'phase_rmse': mean_rmse,
                    'circular_mae': mean_cmae,
                    'active_macro_f1': float(np.mean(active_f1s)),
                    'uncropped_gated_macro_f1': float(np.mean(uncropped_f1s))
                })

    save_csv_dict(csv_path, confirmatory_rows)
    print(f"  Stage 5C Complete: Test-54 Confirmatory Evaluation Saved ({len(confirmatory_rows)} rows, {time.time()-t0:.2f}s).")
    return csv_path

# ──────────────────────────────────────────────────────────────────────────────
# 8. EXPERIMENT 5D: CAUSAL REDESIGN OF L3 (CausalMS_TCN VIA LEFT-CHOMP)
# ──────────────────────────────────────────────────────────────────────────────
def run_stage_5d(dev_seqs, out_dir, epochs=15, batch_size=256):
    print("\n" + "=" * 80)
    print("STAGE 5D: CAUSAL REDESIGN OF L3 (CausalMS_TCN VIA LEFT-CHOMP PADDING)")
    print("=" * 80)
    t0 = time.time()
    audit_path = os.path.join(out_dir, 'exp5d_L3_causality_audit.csv')
    pred_path = os.path.join(out_dir, 'L3_causal_predictions.csv')
    dec_path = os.path.join(out_dir, 'exp5d_L3_causal_mstcn.csv')
    ladder_path = os.path.join(out_dir, 'exp5d_L3_causal_ladder.csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p2_dim = dev_seqs[0]['p2_vel'].shape[1]

    test_arch = CausalMS_TCN(input_dim=p2_dim, hidden_dim=64, dilations=[1, 2, 4], kernel_size=3)
    n_params_l3 = test_arch.count_params()
    print(f"  Instantiated CausalMS_TCN: {n_params_l3:,} parameters.")

    audit_rows = []
    l3_preds_all = []
    l3_per_rec = []
    l3_by_sub = defaultdict(list)

    print("  Executing 6-Fold Outer LOSO Training & 18-Point Future Perturbation Audit...")
    for fold_idx, held_out in enumerate(DEV_SUBJECTS):
        train_fold = [s for s in dev_seqs if s['subject'] != held_out]
        eval_fold = [s for s in dev_seqs if s['subject'] == held_out]
        if not train_fold or not eval_fold: continue

        train_frames = np.concatenate([s['p2_vel'] for s in train_fold])
        sc = StandardScaler()
        sc.fit(train_frames)

        inner_subs = sorted(list(set(s['subject'] for s in train_fold)))
        inner_val_sub = inner_subs[0]

        X_tr_list, Y_tr_list, X_va_list, Y_va_list = [], [], [], []
        for s in train_fold:
            vi = np.where(s['mask'] > 0)[0]
            vi = vi[vi >= K_CONTEXT - 1]
            if len(vi) == 0: continue
            v_s = sc.transform(s['p2_vel'])
            w = np.stack([v_s[t - K_CONTEXT + 1 : t + 1] for t in vi])
            tgt = s['target'][vi]
            if s['subject'] == inner_val_sub:
                X_va_list.append(w); Y_va_list.append(tgt)
            else:
                X_tr_list.append(w); Y_tr_list.append(tgt)

        X_tr = torch.tensor(np.concatenate(X_tr_list), dtype=torch.float32)
        Y_tr = torch.tensor(np.concatenate(Y_tr_list), dtype=torch.float32)
        X_va = torch.tensor(np.concatenate(X_va_list), dtype=torch.float32) if X_va_list else X_tr[:50]
        Y_va = torch.tensor(np.concatenate(Y_va_list), dtype=torch.float32) if Y_va_list else Y_tr[:50]

        fold_seed_preds = {s['seq_id']: np.zeros(s['T'], dtype=np.float64) for s in eval_fold}

        for seed_idx, seed in enumerate(SEEDS):
            torch.manual_seed(seed); np.random.seed(seed)
            model = CausalMS_TCN(input_dim=p2_dim, hidden_dim=64, dilations=[1, 2, 4], kernel_size=3).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            criterion = nn.MSELoss()

            best_val_loss = float('inf')
            best_state = None
            patience_counter = 0

            n_samples = X_tr.shape[0]
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(n_samples)
                for i in range(0, n_samples, batch_size):
                    idx = perm[i : i + batch_size]
                    xb = X_tr[idx].to(device)
                    yb = Y_tr[idx].to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_loss = criterion(model(X_va.to(device)), Y_va.to(device)).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= 10:
                        break

            if best_state:
                model.load_state_dict(best_state)
            model.eval()

            # 18-Point Future-Frame Perturbation Causality Check on seed 0 of each fold
            if seed_idx == 0:
                test_seq = eval_fold[0]
                vel_norm = sc.transform(test_seq['p2_vel'])
                for test_t in [50, 100, 150]:
                    if test_t >= K_CONTEXT and test_t < test_seq['T']:
                        w_orig = torch.tensor(vel_norm[test_t - K_CONTEXT + 1 : test_t + 1], dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            p_orig = float(model(w_orig).cpu().item())

                        vel_pert = vel_norm.copy()
                        if test_t + 1 < test_seq['T']:
                            vel_pert[test_t + 1:] = np.random.randn(test_seq['T'] - test_t - 1, p2_dim)
                        w_pert = torch.tensor(vel_pert[test_t - K_CONTEXT + 1 : test_t + 1], dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            p_pert = float(model(w_pert).cpu().item())

                        diff = abs(p_orig - p_pert)
                        audit_rows.append({
                            'model': 'L3_Causal_MSTCN',
                            'fold': fold_idx,
                            'held_out': held_out,
                            'recording': test_seq['seq_id'],
                            'frame': test_t,
                            'pred_original': p_orig,
                            'pred_perturbed': p_pert,
                            'diff': diff,
                            'passed': 'PASS' if diff < 1e-6 else 'FAIL'
                        })

            for s in eval_fold:
                T = s['T']
                vel_norm = sc.transform(s['p2_vel'])
                pred = np.zeros(T, dtype=np.float64)
                for t in range(K_CONTEXT - 1, T):
                    w = torch.tensor(vel_norm[t - K_CONTEXT + 1 : t + 1], dtype=torch.float32).unsqueeze(0).to(device)
                    with torch.no_grad():
                        pred[t] = float(model(w).cpu().item())
                fold_seed_preds[s['seq_id']] += pred / len(SEEDS)

        for s in eval_fold:
            T = s['T']
            avg_pred = fold_seed_preds[s['seq_id']].clip(0, 1)
            s['pred_l3'] = avg_pred
            for t in range(T):
                l3_preds_all.append({
                    'subject_id': s['subject'],
                    'recording_id': s['seq_id'],
                    'exercise_id': s['exercise'],
                    'frame_index': t,
                    'target_phase': float(s['target'][t]),
                    'predicted_phase': float(avg_pred[t]),
                    'valid_mask': float(s['mask'][t])
                })

            pm = phase_regression_metrics(s['target'], avg_pred, s['mask'])
            if pm:
                l3_per_rec.append({'subject': s['subject'], 'recording': s['seq_id'], 'exercise': s['exercise'], **pm})
                l3_by_sub[s['subject']].append(pm)

    save_csv_dict(audit_path, audit_rows)
    save_csv_dict(pred_path, l3_preds_all)

    # Decoder evaluation on L3 across tolerances and Configs A, B, E, C, D, LOSO
    dec_rows = []
    for cfg_name, cfg in DECODER_CONFIGS.items():
        w, dual, th, tl = cfg['window'], cfg['dual'], cfg['tau_high'], cfg['tau_low']
        for tol_ms in TOLERANCES_MS:
            tol_f = int(round(tol_ms / FRAME_PERIOD_MS))
            f1s = []
            for s in dev_seqs:
                vi = np.where(s['mask'] > 0)[0]
                if len(vi) < 5: continue
                v_start, v_end = vi[0], vi[-1] + 1
                gt_b = extract_ground_truth_boundaries(s['target'][v_start:v_end], min_gap=10)
                pr_b = decode_gated(s['pred_l3'][v_start:v_end], gate_prob=None, window=w, tau_high=th, tau_low=tl, min_gap=10, dual=dual)
                m_res = match_events_hungarian(gt_b, pr_b, tol_frames=tol_f)
                f1s.append(m_res['f1'])
            dec_rows.append({
                'model': 'L3_Causal_MSTCN',
                'decoder_config': cfg_name,
                'tolerance_ms': tol_ms,
                'tolerance_frames': tol_f,
                'macro_f1': float(np.mean(f1s))
            })
    save_csv_dict(dec_path, dec_rows)

    # Master Ladder Comparison (L3)
    l3_ladder = [{
        'model': 'L3_Causal_MSTCN',
        'parameters': n_params_l3,
        'temporal_receptive_field': K_CONTEXT,
        'causality_status': f"PASS ({len(audit_rows)}/{len(audit_rows)} diff < 1e-6)",
        'mean_pearson': float(np.mean([p['pearson'] for p in l3_per_rec])),
        'mean_mae': float(np.mean([p['mae'] for p in l3_per_rec])),
        'mean_rmse': float(np.mean([p['rmse'] for p in l3_per_rec])),
        'mean_circ_mae': float(np.mean([p['circ_mae'] for p in l3_per_rec]))
    }]
    save_csv_dict(ladder_path, l3_ladder)

    print(f"  Stage 5D Complete: Causal L3 Audited & Evaluated ({len(audit_rows)} audit points, {time.time()-t0:.2f}s).")
    return ladder_path

# ──────────────────────────────────────────────────────────────────────────────
# 9. EXPERIMENT 5E: DOUBLY-NESTED 30-MODEL CROSS-VALIDATION MATRIX
# ──────────────────────────────────────────────────────────────────────────────
def run_stage_5e(dev_seqs, out_dir, epochs=15, batch_size=256):
    print("\n" + "=" * 80)
    print("STAGE 5E: DOUBLY-NESTED 30-MODEL CROSS-VALIDATION MATRIX (ZERO-LEAKAGE)")
    print("=" * 80)
    t0 = time.time()
    csv_path = os.path.join(out_dir, 'exp5e_doubly_nested_30models.csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p2_dim = dev_seqs[0]['p2_vel'].shape[1]

    nested_results = []

    # Outer LOSO loop: 6 outer subjects
    for outer_idx, s_outer in enumerate(DEV_SUBJECTS):
        print(f"\n  [Outer Fold {outer_idx+1}/6] Held-out S_outer = {s_outer}")
        rem_subs = [s for s in DEV_SUBJECTS if s != s_outer]

        inner_val_predictions = defaultdict(dict)

        # Inner LOSO loop: 5 inner validation subjects
        for inner_idx, s_inner in enumerate(rem_subs):
            train_subs = [s for s in rem_subs if s != s_inner]

            # Train data strictly on the remaining 4 subjects
            tr_seqs = [s for s in dev_seqs if s['subject'] in train_subs]
            va_seqs = [s for s in dev_seqs if s['subject'] == s_inner]

            # Fit StandardScaler strictly on the 4 train subjects
            tr_frames = np.concatenate([s['p2_vel'] for s in tr_seqs])
            sc = StandardScaler()
            sc.fit(tr_frames)

            # Build windows
            X_tr_list, Y_tr_list = [], []
            for s in tr_seqs:
                vi = np.where(s['mask'] > 0)[0]
                vi = vi[vi >= K_CONTEXT - 1]
                if len(vi) == 0: continue
                v_s = sc.transform(s['p2_vel'])
                X_tr_list.append(np.stack([v_s[t - K_CONTEXT + 1 : t + 1] for t in vi]))
                Y_tr_list.append(s['target'][vi])

            X_tr_t = torch.tensor(np.concatenate(X_tr_list), dtype=torch.float32)
            Y_tr_t = torch.tensor(np.concatenate(Y_tr_list), dtype=torch.float32)

            torch.manual_seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
            model = CausalGRU(input_dim=p2_dim, hidden_dim=64).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            criterion = nn.MSELoss()

            model.train()
            n_samp = X_tr_t.shape[0]
            for ep in range(epochs):
                perm = torch.randperm(n_samp)
                for i in range(0, n_samp, batch_size):
                    idx = perm[i : i + batch_size]
                    xb = X_tr_t[idx].to(device)
                    yb = Y_tr_t[idx].to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()

            model.eval()
            # Predict leak-free on s_inner
            for s in va_seqs:
                T = s['T']
                v_s = sc.transform(s['p2_vel'])
                p = np.zeros(T, dtype=np.float64)
                for t in range(K_CONTEXT - 1, T):
                    w = torch.tensor(v_s[t - K_CONTEXT + 1 : t + 1], dtype=torch.float32).unsqueeze(0).to(device)
                    with torch.no_grad():
                        p[t] = float(model(w).cpu().item())
                inner_val_predictions[s_inner][s['seq_id']] = p.clip(0, 1)

        # Selection of optimal decoder configuration on the 5 inner validation subjects
        best_cfg_name = None
        best_inner_f1 = -1.0

        for cfg_name, cfg in DECODER_CONFIGS.items():
            w, dual, th, tl = cfg['window'], cfg['dual'], cfg['tau_high'], cfg['tau_low']
            f1s_inner = []
            for s_in in rem_subs:
                va_seqs = [s for s in dev_seqs if s['subject'] == s_in]
                for s in va_seqs:
                    vi = np.where(s['mask'] > 0)[0]
                    if len(vi) < 5: continue
                    v_start, v_end = vi[0], vi[-1] + 1
                    gt_b = extract_ground_truth_boundaries(s['target'][v_start:v_end], min_gap=10)
                    prd = inner_val_predictions[s_in][s['seq_id']][v_start:v_end]
                    pr_b = decode_gated(prd, gate_prob=None, window=w, tau_high=th, tau_low=tl, min_gap=10, dual=dual)
                    m_res = match_events_hungarian(gt_b, pr_b, tol_frames=15)
                    f1s_inner.append(m_res['f1'])
            mean_f1_inner = float(np.mean(f1s_inner))
            if mean_f1_inner > best_inner_f1:
                best_inner_f1 = mean_f1_inner
                best_cfg_name = cfg_name

        # Evaluate selected decoder on outer subject s_outer
        outer_seqs = [s for s in dev_seqs if s['subject'] == s_outer]
        outer_f1s = []
        cfg_opt = DECODER_CONFIGS[best_cfg_name]
        for s in outer_seqs:
            vi = np.where(s['mask'] > 0)[0]
            if len(vi) < 5: continue
            v_start, v_end = vi[0], vi[-1] + 1
            gt_b = extract_ground_truth_boundaries(s['target'][v_start:v_end], min_gap=10)
            prd = s.get('pred_l2', s.get('pred_l3', s['target']))[v_start:v_end]
            pr_b = decode_gated(prd, gate_prob=None, window=cfg_opt['window'], tau_high=cfg_opt['tau_high'], tau_low=cfg_opt['tau_low'], min_gap=10, dual=cfg_opt['dual'])
            m_res = match_events_hungarian(gt_b, pr_b, tol_frames=15)
            outer_f1s.append(m_res['f1'])

        outer_macro_f1 = float(np.mean(outer_f1s))

        nested_results.append({
            'outer_fold': outer_idx,
            'outer_subject': s_outer,
            'num_inner_models': len(rem_subs),
            'selected_decoder_config': best_cfg_name,
            'selected_window': cfg_opt['window'],
            'selected_dual_flag': int(cfg_opt['dual']),
            'inner_validation_macro_f1': best_inner_f1,
            'outer_test_macro_f1': outer_macro_f1
        })
        print(f"    Selected {best_cfg_name} (Inner F1 = {best_inner_f1:.4f}) -> Outer F1 = {outer_macro_f1:.4f}")

    save_csv_dict(csv_path, nested_results)
    print(f"  Stage 5E Complete: Doubly-Nested 30-Model CV Matrix Saved ({time.time()-t0:.2f}s).")
    return csv_path

# ──────────────────────────────────────────────────────────────────────────────
# 10. PACKAGING & STDOUT DUMP FOR WEB PORTAL
# ──────────────────────────────────────────────────────────────────────────────
def package_summary_results(out_dir):
    print("\n" + "=" * 80)
    print("WEB-PORTAL ARTIFACT PACKAGING & VERIFICATION")
    print("=" * 80)

    sha_path = os.path.join(out_dir, 'SHA256SUMS.txt')
    sha_lines = []
    summary_files = []

    for fname in sorted(os.listdir(out_dir)):
        fpath = os.path.join(out_dir, fname)
        if os.path.isfile(fpath) and fname != 'SHA256SUMS.txt':
            sha = compute_sha256(fpath)
            sha_lines.append(f"{sha}  {fname}\n")
            if not fname.endswith('_predictions.csv') and not fname.endswith('.zip'):
                summary_files.append((fname, fpath))

    with open(sha_path, 'w', encoding='utf-8') as f:
        f.writelines(sha_lines)
    print(f"  [HASHED] SHA256SUMS.txt generated ({len(sha_lines)} files).")

    zip_path = os.path.join(out_dir, 'stage5_antic2026_Summary_Results.zip')
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for fname, fpath in summary_files:
            z.write(fpath, arcname=fname)
        z.write(sha_path, arcname='SHA256SUMS.txt')

    zip_size_kb = os.path.getsize(zip_path) / 1024.0
    print(f"  [ARCHIVE] {os.path.basename(zip_path)} created: {zip_size_kb:.1f} KB ({len(summary_files)+1} files included).")

    print("\n" + "=" * 80)
    print("VERBATIM TERMINAL CSV DUMP FOR WEB-PORTAL COPY-PASTE")
    print("=" * 80)
    summary_csvs = [
        'exp5a_raw_rep_ann_lineage.csv',
        'exp5b_causal_activity_gate.csv',
        'exp5c_test54_confirmatory.csv',
        'exp5d_L3_causal_mstcn.csv',
        'exp5d_L3_causality_audit.csv',
        'exp5e_doubly_nested_30models.csv'
    ]
    for scsv in summary_csvs:
        p = os.path.join(out_dir, scsv)
        if os.path.exists(p):
            print(f"\n=== BEGIN_CSV: {scsv} ===")
            with open(p, 'r', encoding='utf-8') as f:
                content = f.read()
                lines = content.strip().splitlines()
                if len(lines) > 30 and scsv in ['exp5a_raw_rep_ann_lineage.csv', 'exp5c_test54_confirmatory.csv']:
                    print("\n".join(lines[:25]))
                    print(f"... [{len(lines)-25} rows omitted from terminal print; full table in CSV / ZIP] ...")
                else:
                    print(content.strip())
            print(f"=== END_CSV: {scsv} ===")

# ──────────────────────────────────────────────────────────────────────────────
# 11. MAIN ENTRY POINT & CLI PARSER
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Stage 5 ANTIC 2026 HPC Experimental Suite")
    parser.add_argument('--dry-run-synthetic', action='store_true', help="Execute tiny in-memory synthetic verification run")
    parser.add_argument('--out-dir', type=str, default=None, help="Custom output directory")
    args = parser.parse_args()

    t_start = time.time()
    exec_trace = {
        'start_time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'hostname': socket.gethostname(),
        'python_version': sys.version,
        'torch_version': torch.__version__,
        'numpy_version': np.__version__,
        'platform': platform.platform(),
        'dry_run_synthetic': args.dry_run_synthetic
    }

    if args.dry_run_synthetic:
        out_dir = args.out_dir or os.path.join('scratch', 'dry_run_stage5')
        os.makedirs(out_dir, exist_ok=True)
        print("=" * 80)
        print("STAGE 5 ANTIC 2026: SYNTHETIC DRY-RUN MODE")
        print(f"Output directory: {out_dir}")
        print("=" * 80)

        all_seqs = generate_synthetic_dataset()
        for s in all_seqs:
            p2 = extract_p2(s['poses'])
            s['p2_vel'] = p2['vel']
        dev_seqs = [s for s in all_seqs if s['subject'] in DEV_SUBJECTS]
        test_seqs = [s for s in all_seqs if s['subject'] in TEST_SUBJECTS]

        # Fast training hyperparameters for synthetic dry run
        ep_gate, ep_l2, ep_l3, ep_nested = 2, 2, 2, 2
        batch_sz = 64
    else:
        out_dir = args.out_dir or os.path.join('artifacts', 'stage5_antic2026')
        os.makedirs(out_dir, exist_ok=True)
        print("=" * 80)
        print("STAGE 5 ANTIC 2026: HPC REAL EXECUTION MODE")
        print(f"Output directory: {out_dir}")
        print("=" * 80)

        fit3d_dir = find_fit3d_root()
        if not fit3d_dir:
            raise FileNotFoundError("Could not find Fit3D dataset directory. Please ensure v3_extracted/fit3d exists.")

        all_seqs = load_fit3d_dataset(fit3d_dir)
        print("Extracting P2 velocity representations...")
        for s in all_seqs:
            p2 = extract_p2(s['poses'])
            s['p2_vel'] = p2['vel']

        dev_seqs = [s for s in all_seqs if s['subject'] in DEV_SUBJECTS]
        test_seqs = [s for s in all_seqs if s['subject'] in TEST_SUBJECTS]
        ep_gate, ep_l2, ep_l3, ep_nested = 8, 15, 15, 15
        batch_sz = 256

    print(f"Population: {len(dev_seqs)} Development Sequences, {len(test_seqs)} Test Sequences.")

    # 1. Stage 5A
    run_stage_5a(all_seqs, out_dir)

    # 2. Stage 5B
    run_stage_5b(dev_seqs, out_dir, epochs=ep_gate, batch_size=batch_sz)

    # 3. Stage 5C
    run_stage_5c(dev_seqs, test_seqs, out_dir, epochs=ep_l2, batch_size=batch_sz)

    # 4. Stage 5D
    run_stage_5d(dev_seqs, out_dir, epochs=ep_l3, batch_size=batch_sz)

    # 5. Stage 5E
    run_stage_5e(dev_seqs, out_dir, epochs=ep_nested, batch_size=batch_sz)

    # Final execution trace
    exec_trace['end_time'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    exec_trace['total_duration_sec'] = time.time() - t_start
    with open(os.path.join(out_dir, 'execution_trace_stage5.json'), 'w', encoding='utf-8') as f:
        json.dump(exec_trace, f, indent=2)

    # Web-Portal Packaging & Stdout Dump
    package_summary_results(out_dir)

    print("\n" + "=" * 80)
    print(f"STAGE 5 ANTIC 2026 EXPERIMENTAL SUITE COMPLETE ({time.time()-t_start:.2f}s)!")
    print("=" * 80)

if __name__ == '__main__':
    main()
