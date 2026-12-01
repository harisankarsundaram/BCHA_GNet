#!/usr/bin/env python3
"""
ANTIC 2026 Major Revision — Track B2 (HPC):
Unified Authoritative-P2 Multi-Seed Benchmark, 8-Subject Full LOSO,
Statistical Significance, End-to-End 18/18 Causality Audit, and Streaming Latency.

Closes R2 #2 (unpaired seeds / unified P2), R1 #2 (full 8-subject LOSO),
R1 #3 / R3 #4 (CPU/GPU streaming latency & stateful O(1) GRU benchmark).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from scipy import stats as sp_stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from rev_hpc_common import (
    ALL_8_SUBJECTS,
    DEV_SUBJECTS,
    FIT3D_FPS,
    FRAME_PERIOD_MS,
    TEST_SUBJECTS,
    TOLERANCES_FRAMES,
    TOLERANCES_MS,
    compute_phase_metrics,
    evaluate_cohort_full,
    extract_authoritative_p2,
    load_authoritative_evaluator,
    load_authoritative_p2_fn,
    load_fit3d_sequences,
    save_csv,
    save_manifest,
)

SEEDS_FULL = [42, 123, 456, 789, 2026]
SEEDS_LOSO8 = [42, 123, 456]
K_CONTEXT = 40
DEFAULT_HPC_ROOT = os.environ.get("BCHA_ROOT", ".")


# ------------------------------------------------------------------------------
# 1. EXACT MODEL DEFINITIONS (MATCHING STAGE 4 & STAGE 5 PARAMETER COUNTS)
# ------------------------------------------------------------------------------
class CausalGRU(nn.Module):
    """Unidirectional single-layer causal GRU (hidden_dim=64 -> 22,529 params for D=51)."""

    def __init__(self, input_dim: int = 51, hidden_dim: int = 64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)

    def step(self, x_frame: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """O(1) single-frame causal recurrence: x_frame [B, 1, D] -> (pred [B], h_next [1, B, H])."""
        out, h_next = self.gru(x_frame, h)
        pred = self.head(out[:, -1, :]).squeeze(-1)
        return pred, h_next

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CausalChomp1d(nn.Module):
    """Remove future right-padding steps from left-padded 1D convolution."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size]


class CausalTemporalBlock(nn.Module):
    """Left-padded dilated temporal convolutional residual block."""

    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int, stride: int, dilation: int, dropout: float = 0.1):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop1(self.relu1(self.chomp1(self.conv1(x))))
        out = self.drop2(self.relu2(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class CausalMS_TCN(nn.Module):
    """Left-padded Causal MS-TCN (hidden_dim=64, dilations=[1,2,4], k=3 -> 75,009 params for D=51)."""

    def __init__(self, input_dim: int = 51, hidden_dim: int = 64, dilations: list[int] | None = None, kernel_size: int = 3):
        super().__init__()
        if dilations is None:
            dilations = [1, 2, 4]
        layers = []
        for i, d in enumerate(dilations):
            in_ch = input_dim if i == 0 else hidden_dim
            layers.append(CausalTemporalBlock(in_ch, hidden_dim, kernel_size=kernel_size, stride=1, dilation=d))
        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_trans = x.transpose(1, 2)
        feat = self.network(x_trans)
        return self.fc(feat[:, :, -1]).squeeze(-1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ------------------------------------------------------------------------------
# 2. CAUSAL ADAPTIVE DECODER & RESCALED HYSTERESIS HELPERS
# ------------------------------------------------------------------------------
def affine_q_rescale(x: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    span = max(float(p_high - p_low), 1e-6)
    return np.clip((x - p_low) / span, 0.0, 1.0)


def fast_decode_from_ps(ps: np.ndarray, th: float, tl: float, min_gap: int = 10) -> list[int]:
    high_mask = ps >= th
    low_mask = ps <= tl
    nz = np.flatnonzero(high_mask | low_mask)
    if len(nz) == 0:
        return []
    events, armed, last_t = [], False, -100
    for t in nz.tolist():
        if high_mask[t]:
            armed = True
        elif armed:
            if (t - last_t) >= min_gap:
                events.append(t)
                last_t = t
            armed = False
    return events


def compute_causal_rolling_quantiles(
    ps: np.ndarray,
    window_b: int = 250,
    q_lo: float = 0.05,
    q_hi: float = 0.95,
    warmup: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal trailing rolling quantiles blended with cold-start prior (0.15, 0.85)."""
    import pandas as pd

    s = pd.Series(ps, dtype=np.float64)
    raw_lo = s.rolling(window=window_b, min_periods=1).quantile(q_lo).to_numpy(dtype=np.float64)
    raw_hi = s.rolling(window=window_b, min_periods=1).quantile(q_hi).to_numpy(dtype=np.float64)
    t_idx = np.arange(1, len(ps) + 1, dtype=np.float64)
    beta = np.minimum(1.0, t_idx / float(max(1, warmup)))
    lo_blend = (1.0 - beta) * 0.15 + beta * raw_lo
    hi_blend = (1.0 - beta) * 0.85 + beta * raw_hi
    return lo_blend, hi_blend


def decode_causal_adaptive_hysteresis(
    p_raw: np.ndarray,
    causal_sma_fn,
    window_sma: int = 5,
    window_b: int = 250,
    alpha_hi: float = 0.65,
    alpha_lo: float = 0.35,
    min_span: float = 0.30,
    min_gap: int = 10,
) -> list[int]:
    ps = causal_sma_fn(p_raw, window_sma)
    lo_b, hi_b = compute_causal_rolling_quantiles(ps, window_b=window_b)
    span = np.maximum(hi_b - lo_b, min_span)
    tau_h = np.clip(lo_b + alpha_hi * span, 0.40, 0.85)
    tau_l = np.clip(lo_b + alpha_lo * span, 0.15, np.minimum(0.50, tau_h - 0.10))

    events, armed, last_t = [], False, -100
    for t in range(len(ps)):
        if ps[t] >= tau_h[t]:
            armed = True
        elif armed and ps[t] <= tau_l[t]:
            if (t - last_t) >= min_gap:
                events.append(t)
                last_t = t
            armed = False
    return events


def fit_causal_adaptive_params(
    train_recs: list[dict],
    preds_active_by_key: dict,
    causal_sma_fn,
    match_fn,
    smoke_test: bool,
) -> dict:
    b_grid = [150, 250, 400] if not smoke_test else [250]
    alpha_pairs = [(0.65, 0.35), (0.60, 0.35), (0.60, 0.40), (0.70, 0.30)] if not smoke_test else [(0.65, 0.35)]
    span_grid = [0.30, 0.40] if not smoke_test else [0.30]

    precomp = {}
    for B in b_grid:
        precomp[B] = {}
        for r in train_recs:
            ps = causal_sma_fn(preds_active_by_key[r["key"]], 5)
            lo_b, hi_b = compute_causal_rolling_quantiles(ps, window_b=B)
            precomp[B][r["key"]] = (ps, lo_b, hi_b)

    best_f1 = -1.0
    best_cfg = {"B": 250, "alpha_hi": 0.65, "alpha_lo": 0.35, "min_span": 0.30}
    for B in b_grid:
        for ah, al in alpha_pairs:
            for ms in span_grid:
                f1s = []
                for r in train_recs:
                    ps, lo_b, hi_b = precomp[B][r["key"]]
                    span = np.maximum(hi_b - lo_b, ms)
                    tau_h = np.clip(lo_b + ah * span, 0.40, 0.85)
                    tau_l = np.clip(lo_b + al * span, 0.15, np.minimum(0.50, tau_h - 0.10))
                    ev, armed, last_t = [], False, -100
                    for t in range(len(ps)):
                        if ps[t] >= tau_h[t]:
                            armed = True
                        elif armed and ps[t] <= tau_l[t]:
                            if (t - last_t) >= 10:
                                ev.append(t)
                                last_t = t
                            armed = False
                    f1s.append(match_fn(r["gt_b_active"], ev, tol_frames=15)["f1"])
                mf1 = float(np.mean(f1s))
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_cfg = {"B": B, "alpha_hi": ah, "alpha_lo": al, "min_span": ms}
    return best_cfg


def fit_fold_rescaled_hyst(
    train_recs: list[dict],
    preds_active_by_key: dict,
    causal_sma_fn,
    match_fn,
    smoke_test: bool,
) -> tuple[float, float, int, float, float]:
    tr_vals = np.concatenate([preds_active_by_key[r["key"]] for r in train_recs])
    p_low = float(np.percentile(tr_vals, 5.0))
    p_high = float(np.percentile(tr_vals, 95.0))

    w_grid = [3, 5, 10] if not smoke_test else [5]
    th_grid = [0.55, 0.60, 0.65] if not smoke_test else [0.65]
    tl_grid = [0.35, 0.40, 0.45] if not smoke_test else [0.35]

    best_f1 = -1.0
    best_hp = (5, 0.65, 0.35)
    for w in w_grid:
        smas = {
            r["key"]: causal_sma_fn(affine_q_rescale(preds_active_by_key[r["key"]], p_low, p_high), w)
            for r in train_recs
        }
        for th in th_grid:
            for tl in tl_grid:
                if th <= tl:
                    continue
                mf1 = float(np.mean([
                    match_fn(r["gt_b_active"], fast_decode_from_ps(smas[r["key"]], th, tl), tol_frames=15)["f1"]
                    for r in train_recs
                ]))
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_hp = (w, th, tl)
    return p_low, p_high, best_hp[0], best_hp[1], best_hp[2]


# ------------------------------------------------------------------------------
# 3. LINEAR BASELINES (L0, L1) & NEURAL TRAINING / BATCHED INFERENCE
# ------------------------------------------------------------------------------
def train_eval_linear_fold(
    level: str,
    train_recs: list[dict],
    eval_recs: list[dict],
    K: int = K_CONTEXT,
) -> tuple[dict, dict, float]:
    """Train L0 or L1 closed-form Ridge strictly on train_recs, evaluate on eval_recs."""
    inner_subs = sorted({r["subject"] for r in train_recs})
    val_sub = inner_subs[0]

    alphas = [0.01, 0.1, 1.0, 10.0, 100.0] if level == "L0" else [0.1, 1.0, 10.0]

    def build_xy(recs_sub: list[dict], stride_end: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for r in recs_sub:
            vi = np.where(r["mask_full"] > 0)[0]
            if stride_end > 1:
                vi = vi[vi >= stride_end - 1]
            if len(vi) == 0:
                continue
            if level == "L0":
                xs.append(r["p2_vel"][vi].astype(np.float64))
            else:
                xs.append(np.stack([r["p2_vel"][t - K + 1 : t + 1].reshape(-1) for t in vi]).astype(np.float64))
            ys.append(r["tgt_full"][vi].astype(np.float64))
        return np.concatenate(xs), np.concatenate(ys)

    tr_inner = [r for r in train_recs if r["subject"] != val_sub]
    va_inner = [r for r in train_recs if r["subject"] == val_sub]
    stride = 1 if level == "L0" else K
    X_itr, Y_itr = build_xy(tr_inner if tr_inner else train_recs, stride)
    X_iva, Y_iva = build_xy(va_inner if va_inner else train_recs, stride)

    sc_in = StandardScaler().fit(X_itr)
    X_itr_s = sc_in.transform(X_itr)
    X_iva_s = sc_in.transform(X_iva)

    best_alpha, best_r = alphas[0], -2.0
    for alpha in alphas:
        reg = Ridge(alpha=alpha).fit(X_itr_s, Y_itr)
        p = reg.predict(X_iva_s)
        if np.std(p) > 1e-8 and np.std(Y_iva) > 1e-8:
            r_val = float(sp_stats.pearsonr(p, Y_iva)[0])
        else:
            r_val = -1.0
        if np.isfinite(r_val) and r_val > best_r:
            best_r = r_val
            best_alpha = alpha

    X_tr, Y_tr = build_xy(train_recs, stride)
    sc = StandardScaler().fit(X_tr)
    reg = Ridge(alpha=best_alpha).fit(sc.transform(X_tr), Y_tr)

    def predict_seq(vel: np.ndarray) -> np.ndarray:
        T = vel.shape[0]
        if level == "L0":
            return np.clip(reg.predict(sc.transform(vel.astype(np.float64))), 0.0, 1.0)
        pred = np.zeros(T, dtype=np.float64)
        if T >= K:
            wins = np.lib.stride_tricks.sliding_window_view(vel.astype(np.float64), K, axis=0)
            # sliding_window_view shape is [T-K+1, D, K] -> transpose to [T-K+1, K, D] -> flatten
            wins = np.transpose(wins, (0, 2, 1)).reshape(T - K + 1, -1)
            pred[K - 1 :] = reg.predict(sc.transform(wins))
        return np.clip(pred, 0.0, 1.0)

    preds_full = {}
    preds_active = {}
    for r in eval_recs:
        pf = predict_seq(r["p2_vel"])
        preds_full[r["key"]] = pf
        preds_active[r["key"]] = pf[r["v_start"] : r["v_end"]]
    return preds_full, preds_active, float(best_alpha)


def predict_neural_batched(model: nn.Module, vel_norm: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    """Fast deterministic batched window prediction over causal windows [t-K+1 : t+1]."""
    T = vel_norm.shape[0]
    pred = np.zeros(T, dtype=np.float64)
    if T < K_CONTEXT:
        return pred
    # sliding_window_view produces [T-K+1, D, K]; transpose -> [T-K+1, K, D]
    wins = np.transpose(np.lib.stride_tricks.sliding_window_view(vel_norm, K_CONTEXT, axis=0), (0, 2, 1))
    wins_t = torch.from_numpy(np.ascontiguousarray(wins, dtype=np.float32))
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, wins_t.shape[0], batch_size):
            xb = wins_t[i : i + batch_size].to(device)
            outs.append(model(xb).cpu().numpy())
    pred[K_CONTEXT - 1 :] = np.concatenate(outs).astype(np.float64)
    return np.clip(pred, 0.0, 1.0)


def train_neural_fold(
    arch_name: str,
    seed: int,
    train_recs: list[dict],
    device: torch.device,
    epochs: int,
    batch_size: int = 256,
) -> tuple[nn.Module, StandardScaler, dict]:
    """Train CausalGRU (L2) or CausalMS_TCN (L3-Causal) on train_recs with inner early stopping."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    p2_dim = train_recs[0]["p2_vel"].shape[1]
    inner_subs = sorted({r["subject"] for r in train_recs})
    inner_val_sub = inner_subs[0]

    # Fit StandardScaler strictly on training frames (excluding held-out eval fold)
    tr_frames = np.concatenate([r["p2_vel"] for r in train_recs], axis=0)
    scaler = StandardScaler().fit(tr_frames)

    X_tr_list, Y_tr_list, X_va_list, Y_va_list = [], [], [], []
    for r in train_recs:
        vi = np.where(r["mask_full"] > 0)[0]
        vi = vi[vi >= K_CONTEXT - 1]
        if len(vi) == 0:
            continue
        v_s = scaler.transform(r["p2_vel"]).astype(np.float32)
        wins = np.stack([v_s[t - K_CONTEXT + 1 : t + 1] for t in vi])
        tgts = r["tgt_full"][vi].astype(np.float32)
        if r["subject"] == inner_val_sub and len(inner_subs) > 1:
            X_va_list.append(wins)
            Y_va_list.append(tgts)
        else:
            X_tr_list.append(wins)
            Y_tr_list.append(tgts)

    X_tr = torch.from_numpy(np.concatenate(X_tr_list, axis=0))
    Y_tr = torch.from_numpy(np.concatenate(Y_tr_list, axis=0))
    if X_va_list:
        X_va = torch.from_numpy(np.concatenate(X_va_list, axis=0))
        Y_va = torch.from_numpy(np.concatenate(Y_va_list, axis=0))
    else:
        X_va = X_tr[:128]
        Y_va = Y_tr[:128]

    if arch_name == "L2":
        model = CausalGRU(input_dim=p2_dim, hidden_dim=64).to(device)
    elif arch_name == "L3_Causal":
        model = CausalMS_TCN(input_dim=p2_dim, hidden_dim=64, dilations=[1, 2, 4], kernel_size=3).to(device)
    else:
        raise ValueError(f"Unknown arch_name: {arch_name}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0
    patience = 10
    epochs_run = 0
    t0 = time.perf_counter()

    n_samples = X_tr.shape[0]
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr[idx].to(device, non_blocking=True)
            yb = Y_tr[idx].to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, X_va.shape[0], 1024):
                xv = X_va[i : i + 1024].to(device)
                yv = Y_va[i : i + 1024].to(device)
                val_losses.append(criterion(model(xv), yv).item() * len(xv))
        val_loss = sum(val_losses) / max(1, X_va.shape[0])
        epochs_run = ep + 1

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    info = {
        "n_params": model.count_params(),
        "epochs_run": epochs_run,
        "best_val_mse": best_val_loss,
        "train_sec": time.perf_counter() - t0,
    }
    return model, scaler, info


# ------------------------------------------------------------------------------
# 4. STATISTICAL SIGNIFICANCE & BOOTSTRAP HELPERS
# ------------------------------------------------------------------------------
def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    diff = a - b
    mean_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_diff, float(lo), float(hi)


def compute_statistical_comparisons(per_rec_f1: dict[str, dict], recs: list[dict]) -> list[dict]:
    """Compare L2 vs L3_Causal, L2 vs L1, L2 vs L0 across matched recordings (n=162) & subjects (n=6)."""
    pairs = [
        ("L2_5seed_ens", "L3_Causal_5seed_ens"),
        ("L2_5seed_ens", "L1_Ridge"),
        ("L2_5seed_ens", "L0_Ridge"),
        ("L3_Causal_5seed_ens", "L1_Ridge"),
    ]
    rows = []
    subs = sorted({r["subject"] for r in recs})
    for m_a, m_b in pairs:
        if m_a not in per_rec_f1 or m_b not in per_rec_f1:
            continue
        arr_a = np.array([per_rec_f1[m_a][r["key"]] for r in recs], dtype=np.float64)
        arr_b = np.array([per_rec_f1[m_b][r["key"]] for r in recs], dtype=np.float64)
        diff_mean, ci_lo, ci_hi = paired_bootstrap_ci(arr_a, arr_b)
        diffs_nz = arr_a - arr_b
        if np.all(np.abs(diffs_nz) < 1e-12):
            w_stat, p_val = 0.0, 1.0
        else:
            w_stat, p_val = sp_stats.wilcoxon(arr_a, arr_b, zero_method="wilcox")

        # Subject-level paired mean
        sub_a = np.array([np.mean([per_rec_f1[m_a][r["key"]] for r in recs if r["subject"] == s]) for s in subs])
        sub_b = np.array([np.mean([per_rec_f1[m_b][r["key"]] for r in recs if r["subject"] == s]) for s in subs])
        sub_diff, sub_lo, sub_hi = paired_bootstrap_ci(sub_a, sub_b, n_boot=5000)

        rows.append({
            "model_A": m_a,
            "model_B": m_b,
            "n_recordings": len(recs),
            "rec_mean_A": float(np.mean(arr_a)),
            "rec_mean_B": float(np.mean(arr_b)),
            "rec_diff_A_minus_B": diff_mean,
            "rec_diff_95ci_low": ci_lo,
            "rec_diff_95ci_high": ci_hi,
            "wilcoxon_stat": float(w_stat),
            "wilcoxon_p_value": float(p_val),
            "n_subjects": len(subs),
            "sub_mean_A": float(np.mean(sub_a)),
            "sub_mean_B": float(np.mean(sub_b)),
            "sub_diff_A_minus_B": sub_diff,
            "sub_diff_95ci_low": sub_lo,
            "sub_diff_95ci_high": sub_hi,
        })
    return rows


# ------------------------------------------------------------------------------
# 5. END-TO-END 18/18 CAUSALITY AUDIT & STREAMING LATENCY BENCHMARK
# ------------------------------------------------------------------------------
def run_end_to_end_causality_audit(
    recs: list[dict],
    construct_rep_fn,
    causal_sma_fn,
    device: torch.device,
) -> list[dict]:
    """
    18/18 raw-pose future-perturbation test per model:
    raw COCO poses[t_cut+1:] corrupted -> recompute authoritative P2 -> neural inference -> SMA + Config D.
    """
    p2_dim = recs[0]["p2_vel"].shape[1]
    scaler = StandardScaler().fit(np.concatenate([r["p2_vel"] for r in recs[:6]], axis=0))

    models = {
        "L2_CausalGRU": CausalGRU(input_dim=p2_dim, hidden_dim=64).to(device).eval(),
        "L3_CausalMS_TCN": CausalMS_TCN(input_dim=p2_dim, hidden_dim=64, dilations=[1, 2, 4], kernel_size=3).to(device).eval(),
    }

    rng = np.random.default_rng(2026)
    dev_subs = sorted({r["subject"] for r in recs if r["subject"] in DEV_SUBJECTS})
    audit_rows = []

    for m_name, model in models.items():
        for sub in dev_subs:
            rec = next(r for r in recs if r["subject"] == sub)
            poses = rec["poses_coco"]
            T = poses.shape[0]
            base_p2 = extract_authoritative_p2(poses, construct_rep_fn, fps=FIT3D_FPS)["vel"]
            base_norm = scaler.transform(base_p2).astype(np.float32)
            base_pred = predict_neural_batched(model, base_norm, device)
            base_sma = causal_sma_fn(base_pred, 5)
            base_ev = fast_decode_from_ps(base_sma, 0.65, 0.35, min_gap=10)

            for frac in (0.25, 0.50, 0.75):
                t_cut = max(K_CONTEXT + 5, min(T - 5, int(T * frac)))
                pert_poses = poses.copy()
                pert_poses[t_cut + 1 :] += rng.normal(0.0, 2.0, size=pert_poses[t_cut + 1 :].shape).astype(np.float32)
                pert_p2 = extract_authoritative_p2(pert_poses, construct_rep_fn, fps=FIT3D_FPS)["vel"]
                pert_norm = scaler.transform(pert_p2).astype(np.float32)
                pert_pred = predict_neural_batched(model, pert_norm, device)
                pert_sma = causal_sma_fn(pert_pred, 5)
                pert_ev = fast_decode_from_ps(pert_sma, 0.65, 0.35, min_gap=10)

                p2_diff = float(np.max(np.abs(base_p2[: t_cut + 1] - pert_p2[: t_cut + 1])))
                pred_diff = float(np.max(np.abs(base_pred[: t_cut + 1] - pert_pred[: t_cut + 1])))
                sma_diff = float(np.max(np.abs(base_sma[: t_cut + 1] - pert_sma[: t_cut + 1])))
                prefix_ev_match = ([e for e in base_ev if e <= t_cut] == [e for e in pert_ev if e <= t_cut])

                passed = (p2_diff < 1e-5) and (pred_diff < 1e-5) and (sma_diff < 1e-5) and prefix_ev_match
                assert passed, f"Causality failure on {m_name} {sub} frac={frac}: p2={p2_diff}, pred={pred_diff}"
                audit_rows.append({
                    "model": m_name,
                    "subject": sub,
                    "cut_fraction": frac,
                    "t_cut": t_cut,
                    "T_full": T,
                    "max_p2_prefix_diff": p2_diff,
                    "max_pred_prefix_diff": pred_diff,
                    "max_sma_prefix_diff": sma_diff,
                    "prefix_events_identical": int(prefix_ev_match),
                    "status": "PASS",
                })
    return audit_rows


def _bench_latencies(fn, warmup: int = 50, iters: int = 500, sync_cuda: bool = False) -> dict:
    for _ in range(warmup):
        fn()
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95.0)),
        "p99_ms": float(np.percentile(arr, 99.0)),
        "throughput_fps": float(1000.0 / max(mean_ms, 1e-9)),
    }


def _incremental_p2_step(pose_t: np.ndarray, q_prev: np.ndarray, dt: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Single-frame causal body-centric P2 rotation, torso scaling, and backward velocity."""
    mid_hip = 0.5 * (pose_t[11] + pose_t[12])
    mid_sh = 0.5 * (pose_t[5] + pose_t[6])
    torso_len = max(float(np.linalg.norm(mid_sh - mid_hip)), 1e-4)
    hip_vec = pose_t[12] - pose_t[11]
    up = (mid_sh - mid_hip) / torso_len
    right = hip_vec - np.dot(hip_vec, up) * up
    rn = float(np.linalg.norm(right))
    right = right / rn if rn > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    fwd = np.cross(up, right)
    R = np.stack([right, up, fwd], axis=1)  # [3, 3]
    q_cur = ((pose_t - mid_hip) @ R / torso_len).reshape(-1)
    v_cur = (q_cur - q_prev) / dt
    return v_cur.astype(np.float32), q_cur.astype(np.float32)


def run_latency_benchmark(sample_rec: dict, device: torch.device, smoke_test: bool) -> list[dict]:
    """Benchmark CPU (1-thread and multi-thread) and GPU single-frame streaming latency."""
    p2_dim = 51
    iters = 150 if smoke_test else 600
    warmup = 30 if smoke_test else 100

    l2_cpu = CausalGRU(p2_dim, 64).eval()
    l3_cpu = CausalMS_TCN(p2_dim, 64, [1, 2, 4], 3).eval()
    reg_l0 = Ridge(alpha=1.0).fit(np.random.randn(200, p2_dim), np.random.randn(200))
    reg_l1 = Ridge(alpha=1.0).fit(np.random.randn(200, K_CONTEXT * p2_dim), np.random.randn(200))

    # Gate 4 Torture Test: Assert CausalGRU.step() exact equivalence over 40-frame window
    x_win = torch.randn(1, K_CONTEXT, p2_dim)
    with torch.no_grad():
        y_win = float(l2_cpu(x_win).item())
        h = None
        y_step = 0.0
        for t in range(K_CONTEXT):
            y_step, h = l2_cpu.step(x_win[:, t : t + 1, :], h)
        assert abs(y_win - float(y_step.item())) < 1e-5, f"GRU.step parity failed: {y_win} vs {y_step}"

    rows = []
    pose_t = sample_rec["poses_coco"][10].copy()
    q_prev = np.zeros(51, dtype=np.float32)
    x_frame_np = sample_rec["p2_vel"][40].reshape(1, -1).astype(np.float64)
    x_win_np = sample_rec["p2_vel"][1 : 1 + K_CONTEXT].reshape(1, -1).astype(np.float64)
    x_win_t = torch.from_numpy(sample_rec["p2_vel"][1 : 1 + K_CONTEXT]).unsqueeze(0).float()
    x_step_t = x_win_t[:, -1:, :]
    h_state = torch.zeros(1, 1, 64, dtype=torch.float32)

    from collections import deque
    sma_buf = deque([0.5] * 5, maxlen=5)

    def _run_cpu_suite(tag: str, n_threads: int) -> None:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(n_threads)
        try:
            b_p2 = _bench_latencies(lambda: _incremental_p2_step(pose_t, q_prev), warmup, iters)
            b_l0 = _bench_latencies(lambda: reg_l0.predict(x_frame_np), warmup, iters)
            b_l1 = _bench_latencies(lambda: reg_l1.predict(x_win_np), warmup, iters)

            def _l2_win():
                with torch.no_grad():
                    return l2_cpu(x_win_t)

            def _l2_step():
                with torch.no_grad():
                    return l2_cpu.step(x_step_t, h_state)

            def _l3_win():
                with torch.no_grad():
                    return l3_cpu(x_win_t)

            def _dec_step():
                sma_buf.append(0.55)
                _ = sum(sma_buf) / len(sma_buf)

            def _e2e_l2_step():
                v, _ = _incremental_p2_step(pose_t, q_prev)
                xt = torch.from_numpy(v).view(1, 1, 51)
                with torch.no_grad():
                    p, _ = l2_cpu.step(xt, h_state)
                sma_buf.append(float(p.item()))
                _ = sum(sma_buf) / len(sma_buf)

            for name, stat in [
                ("P2_Incremental_Step", b_p2),
                ("L0_Ridge_Step", b_l0),
                ("L1_Ridge_Window40", b_l1),
                ("L2_CausalGRU_Window40", _bench_latencies(_l2_win, warmup, iters)),
                ("L2_CausalGRU_StatefulO1_Step", _bench_latencies(_l2_step, warmup, iters)),
                ("L3_CausalMS_TCN_Window40", _bench_latencies(_l3_win, warmup, iters)),
                ("SMA5_Hyst_DecodeStep", _bench_latencies(_dec_step, warmup, iters)),
                ("EndToEnd_P2_L2StatefulO1_Decode", _bench_latencies(_e2e_l2_step, warmup, iters)),
            ]:
                rows.append({"backend": tag, "num_threads": n_threads, "component": name, "budget_ms_50hz": FRAME_PERIOD_MS, **stat})
        finally:
            torch.set_num_threads(prev_threads)

    _run_cpu_suite("CPU_1Thread", 1)
    _run_cpu_suite(f"CPU_MultiThread_{os.cpu_count() or 4}", min(8, os.cpu_count() or 4))

    if device.type == "cuda":
        l2_gpu = CausalGRU(p2_dim, 64).to(device).eval()
        l3_gpu = CausalMS_TCN(p2_dim, 64, [1, 2, 4], 3).to(device).eval()
        xg_win = x_win_t.to(device)
        xg_step = x_step_t.to(device)
        hg_state = h_state.to(device)

        def _l2g_win():
            with torch.no_grad():
                return l2_gpu(xg_win)

        def _l2g_step():
            with torch.no_grad():
                return l2_gpu.step(xg_step, hg_state)

        def _l3g_win():
            with torch.no_grad():
                return l3_gpu(xg_win)

        for name, stat in [
            ("L2_CausalGRU_Window40", _bench_latencies(_l2g_win, warmup, iters, sync_cuda=True)),
            ("L2_CausalGRU_StatefulO1_Step", _bench_latencies(_l2g_step, warmup, iters, sync_cuda=True)),
            ("L3_CausalMS_TCN_Window40", _bench_latencies(_l3g_win, warmup, iters, sync_cuda=True)),
        ]:
            rows.append({"backend": f"CUDA_{torch.cuda.get_device_name(0)}", "num_threads": 0, "component": name, "budget_ms_50hz": FRAME_PERIOD_MS, **stat})

    return rows


# ------------------------------------------------------------------------------
# 6. MAIN ORCHESTRATOR
# ------------------------------------------------------------------------------
def run_b2_multiseed(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[B2] Root={args.root} | Fit3D={args.fit3d_root} | Out={args.out_dir} | Device={device} | Smoke={args.smoke_test}")

    ev = load_authoritative_evaluator(args.repo_root)
    construct_rep_fn = load_authoritative_p2_fn(args.repo_root)
    all_seqs = load_fit3d_sequences(
        fit3d_root=args.fit3d_root,
        repo_root=args.repo_root,
        extract_gt_fn=ev["extract_ground_truth_boundaries"],
        construct_rep_fn=construct_rep_fn,
        min_T=K_CONTEXT + 5,
        smoke_test=args.smoke_test,
    )
    dev_seqs = [s for s in all_seqs if s["subject"] in DEV_SUBJECTS]
    test_seqs = [s for s in all_seqs if s["subject"] in TEST_SUBJECTS]
    print(f"[B2] Loaded Dev6={len(dev_seqs)} recs, Test54={len(test_seqs)} recs, All={len(all_seqs)} recs")

    # Verify parameter counts exactly match paper
    p2_dim = dev_seqs[0]["p2_vel"].shape[1]
    assert p2_dim == 51
    l2_params = CausalGRU(51, 64).count_params()
    l3_params = CausalMS_TCN(51, 64, [1, 2, 4], 3).count_params()
    assert l2_params == 22529, f"Expected L2=22,529 params, got {l2_params}"
    assert l3_params == 75009, f"Expected L3=75,009 params, got {l3_params}"
    print(f"[B2] Verified param counts: L2={l2_params:,}, L3-Causal={l3_params:,}")

    seeds = [42, 123] if args.smoke_test else SEEDS_FULL
    seeds_loso8 = [42, 123] if args.smoke_test else SEEDS_LOSO8
    epochs = 2 if args.smoke_test else args.epochs

    # ── PART 1: L0 & L1 CLOSED-FORM DETERMINISM ON AUTHORITATIVE P2 ────────────
    print("\n[Part 1] L0 & L1 Closed-Form Dev6 LOSO + Determinism Check...")
    linear_dev_preds = {}
    linear_rows = []
    for level in ("L0", "L1"):
        p_full_by_seed = {}
        p_act_by_seed = {}
        # Check deterministic invariance across two seed runs (np/sklearn deterministic)
        for s_check in seeds[:2]:
            np.random.seed(s_check)
            pf_all, pa_all = {}, {}
            for held_out in DEV_SUBJECTS:
                tr = [r for r in dev_seqs if r["subject"] != held_out]
                ev_r = [r for r in dev_seqs if r["subject"] == held_out]
                if not tr or not ev_r:
                    continue
                pf, pa, _ = train_eval_linear_fold(level, tr, ev_r)
                pf_all.update(pf)
                pa_all.update(pa)
            p_full_by_seed[s_check] = pf_all
            p_act_by_seed[s_check] = pa_all

        max_seed_diff = max(
            float(np.max(np.abs(p_full_by_seed[seeds[0]][r["key"]] - p_full_by_seed[seeds[1]][r["key"]])))
            for r in dev_seqs
        )
        assert max_seed_diff < 1e-12, f"{level} not deterministic: diff={max_seed_diff}"
        pa_map = p_act_by_seed[seeds[0]]
        linear_dev_preds[f"{level}_Ridge"] = pa_map

        # Fixed Config D & FoldQuantile_Rescaled_TunedHyst
        dec_fixed = {
            r["key"]: ev["decode_dual_threshold"](pa_map[r["key"]], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
            for r in dev_seqs
        }
        dec_rescaled = {}
        for held_out in DEV_SUBJECTS:
            tr = [r for r in dev_seqs if r["subject"] != held_out]
            ev_r = [r for r in dev_seqs if r["subject"] == held_out]
            if not tr or not ev_r:
                continue
            lo, hi, w, th, tl = fit_fold_rescaled_hyst(tr, pa_map, ev["causal_trailing_sma"], ev["match_events_hungarian"], args.smoke_test)
            for r in ev_r:
                ps_cal = ev["causal_trailing_sma"](affine_q_rescale(pa_map[r["key"]], lo, hi), w)
                dec_rescaled[r["key"]] = fast_decode_from_ps(ps_cal, th, tl)

        pm_list = [compute_phase_metrics(r["tgt_active"], pa_map[r["key"]]) for r in dev_seqs]
        mean_r = float(np.mean([m["pearson_r"] for m in pm_list]))
        mean_mae = float(np.mean([m["phase_mae"] for m in pm_list]))

        for dec_name, d_map in [("Fixed_ConfigD", dec_fixed), ("FoldQuantile_Rescaled_TunedHyst", dec_rescaled)]:
            s_rows, _ = evaluate_cohort_full(dev_seqs, d_map, ev["match_events_hungarian"], TOLERANCES_MS)
            for sr in s_rows:
                linear_rows.append({
                    "protocol": "Dev6_LOSO",
                    "model": level,
                    "decoder": dec_name,
                    "seed_determinism_max_diff": max_seed_diff,
                    "pearson_r": mean_r,
                    "phase_mae": mean_mae,
                    **sr,
                })

    save_csv(os.path.join(args.out_dir, "b2_linear_determinism_dev6.csv"), linear_rows, args.repo_root)

    # ── PART 2: MATCHED 5-SEED L2 vs L3-CAUSAL ON DEV6 LOSO ───────────────────
    print("\n[Part 2] Matched 5-Seed L2 vs L3-Causal on Dev6 LOSO...")
    per_seed_rows = []
    summary_rows = []
    per_rec_rows = []
    stat_f1_300 = {}  # model_label -> {rec_key: f1 at ±300ms}

    for level in ("L0_Ridge", "L1_Ridge"):
        stat_f1_300[level] = {}
        pa_map = linear_dev_preds[level]
        for r in dev_seqs:
            pr_b = ev["decode_dual_threshold"](pa_map[r["key"]], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
            stat_f1_300[level][r["key"]] = ev["match_events_hungarian"](r["gt_b_active"], pr_b, tol_frames=15)["f1"]

    dev_preds_all_seeds = {}  # arch -> seed -> {key: pred_active}
    for arch in ("L2", "L3_Causal"):
        dev_preds_all_seeds[arch] = {}
        seed_cfgd_f1_300 = []
        seed_adapt_f1_300 = []

        for seed in seeds:
            pa_map = {}
            train_secs = []
            for held_out in DEV_SUBJECTS:
                tr = [r for r in dev_seqs if r["subject"] != held_out]
                ev_r = [r for r in dev_seqs if r["subject"] == held_out]
                if not tr or not ev_r:
                    continue
                model, sc, info = train_neural_fold(arch, seed, tr, device, epochs=epochs)
                train_secs.append(info["train_sec"])
                for r in ev_r:
                    v_norm = sc.transform(r["p2_vel"]).astype(np.float32)
                    pf = predict_neural_batched(model, v_norm, device)
                    pa_map[r["key"]] = pf[r["v_start"] : r["v_end"]]

            dev_preds_all_seeds[arch][seed] = pa_map
            pm_list = [compute_phase_metrics(r["tgt_active"], pa_map[r["key"]]) for r in dev_seqs]
            mean_r = float(np.mean([m["pearson_r"] for m in pm_list]))
            mean_mae = float(np.mean([m["phase_mae"] for m in pm_list]))

            dec_cfgd = {
                r["key"]: ev["decode_dual_threshold"](pa_map[r["key"]], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
                for r in dev_seqs
            }
            dec_adapt = {}
            for held_out in DEV_SUBJECTS:
                tr = [r for r in dev_seqs if r["subject"] != held_out]
                ev_r = [r for r in dev_seqs if r["subject"] == held_out]
                if not tr or not ev_r:
                    continue
                cfg_a = fit_causal_adaptive_params(tr, pa_map, ev["causal_trailing_sma"], ev["match_events_hungarian"], args.smoke_test)
                for r in ev_r:
                    dec_adapt[r["key"]] = decode_causal_adaptive_hysteresis(
                        pa_map[r["key"]], ev["causal_trailing_sma"], window_sma=5,
                        window_b=cfg_a["B"], alpha_hi=cfg_a["alpha_hi"], alpha_lo=cfg_a["alpha_lo"], min_span=cfg_a["min_span"],
                    )

            for dec_name, d_map in [("Fixed_ConfigD", dec_cfgd), ("Causal_Adaptive_Hyst", dec_adapt)]:
                s_rows, _ = evaluate_cohort_full(dev_seqs, d_map, ev["match_events_hungarian"], TOLERANCES_MS)
                for sr in s_rows:
                    per_seed_rows.append({
                        "protocol": "Dev6_LOSO",
                        "model": arch,
                        "seed": seed,
                        "decoder": dec_name,
                        "mean_fold_train_sec": float(np.mean(train_secs)),
                        "pearson_r": mean_r,
                        "phase_mae": mean_mae,
                        **sr,
                    })
                    if sr["tolerance_ms"] == 300:
                        if dec_name == "Fixed_ConfigD":
                            seed_cfgd_f1_300.append(sr["recording_macro_f1"])
                        else:
                            seed_adapt_f1_300.append(sr["recording_macro_f1"])

        # 5-seed probability ensemble across seeds
        ens_pa = {
            r["key"]: np.mean([dev_preds_all_seeds[arch][s][r["key"]] for s in seeds], axis=0)
            for r in dev_seqs
        }
        pm_ens = [compute_phase_metrics(r["tgt_active"], ens_pa[r["key"]]) for r in dev_seqs]
        ens_r = float(np.mean([m["pearson_r"] for m in pm_ens]))
        ens_mae = float(np.mean([m["phase_mae"] for m in pm_ens]))

        dec_ens_cfgd = {
            r["key"]: ev["decode_dual_threshold"](ens_pa[r["key"]], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
            for r in dev_seqs
        }
        dec_ens_adapt = {}
        for held_out in DEV_SUBJECTS:
            tr = [r for r in dev_seqs if r["subject"] != held_out]
            ev_r = [r for r in dev_seqs if r["subject"] == held_out]
            if not tr or not ev_r:
                continue
            cfg_a = fit_causal_adaptive_params(tr, ens_pa, ev["causal_trailing_sma"], ev["match_events_hungarian"], args.smoke_test)
            for r in ev_r:
                dec_ens_adapt[r["key"]] = decode_causal_adaptive_hysteresis(
                    ens_pa[r["key"]], ev["causal_trailing_sma"], window_sma=5,
                    window_b=cfg_a["B"], alpha_hi=cfg_a["alpha_hi"], alpha_lo=cfg_a["alpha_lo"], min_span=cfg_a["min_span"],
                )

        stat_key = f"{arch}_5seed_ens"
        stat_f1_300[stat_key] = {}
        for r in dev_seqs:
            f1_rec = ev["match_events_hungarian"](r["gt_b_active"], dec_ens_cfgd[r["key"]], tol_frames=15)["f1"]
            stat_f1_300[stat_key][r["key"]] = f1_rec

        for dec_name, d_map in [("Fixed_ConfigD", dec_ens_cfgd), ("Causal_Adaptive_Hyst", dec_ens_adapt)]:
            s_rows, rec_rows = evaluate_cohort_full(dev_seqs, d_map, ev["match_events_hungarian"], TOLERANCES_MS)
            for sr in s_rows:
                # Aggregate Mean +- SD across individual seeds at matching decoder & tolerance
                m_vals = [
                    row["recording_macro_f1"]
                    for row in per_seed_rows
                    if row["model"] == arch and row["decoder"] == dec_name and row["tolerance_ms"] == sr["tolerance_ms"]
                ]
                m_sub_vals = [
                    row["subject_macro_f1_mean"]
                    for row in per_seed_rows
                    if row["model"] == arch and row["decoder"] == dec_name and row["tolerance_ms"] == sr["tolerance_ms"]
                ]
                m_r_vals = [
                    row["pearson_r"]
                    for row in per_seed_rows
                    if row["model"] == arch and row["decoder"] == dec_name and row["tolerance_ms"] == sr["tolerance_ms"]
                ]
                summary_rows.append({
                    "protocol": "Dev6_LOSO",
                    "model": arch,
                    "decoder": dec_name,
                    "n_seeds": len(seeds),
                    "seed_mean_pearson_r": float(np.mean(m_r_vals)),
                    "seed_std_pearson_r": float(np.std(m_r_vals, ddof=0)),
                    "seed_mean_rec_macro_f1": float(np.mean(m_vals)),
                    "seed_std_rec_macro_f1": float(np.std(m_vals, ddof=0)),
                    "seed_mean_sub_macro_f1": float(np.mean(m_sub_vals)),
                    "seed_std_sub_macro_f1": float(np.std(m_sub_vals, ddof=0)),
                    "ensemble_pearson_r": ens_r,
                    "ensemble_phase_mae": ens_mae,
                    **{f"ensemble_{k}": v for k, v in sr.items()},
                })
            if dec_name == "Fixed_ConfigD":
                for rr in rec_rows:
                    if rr["tolerance_ms"] == 300:
                        per_rec_rows.append({"model": arch, "decoder": dec_name, **rr})

    save_csv(os.path.join(args.out_dir, "b2_dev6_per_seed_metrics.csv"), per_seed_rows, args.repo_root)
    save_csv(os.path.join(args.out_dir, "b2_dev6_summary.csv"), summary_rows, args.repo_root)
    save_csv(os.path.join(args.out_dir, "b2_dev6_per_recording_f1.csv"), per_rec_rows, args.repo_root)

    stat_rows = compute_statistical_comparisons(stat_f1_300, dev_seqs)
    save_csv(os.path.join(args.out_dir, "b2_statistical_tests.csv"), stat_rows, args.repo_root)

    # ── PART 3: PROTOCOL 2 — TEST54 CONFIRMATORY (L0, L1, L2, L3-CAUSAL) ───────
    print("\n[Part 3] Test54 Blinded Confirmatory Evaluation (5 seeds L2 & L3-Causal + L0/L1)...")
    test54_rows = []
    # L0 & L1 trained strictly on Dev6 -> Test54
    for level in ("L0", "L1"):
        _, pa_test, _ = train_eval_linear_fold(level, dev_seqs, test_seqs)
        pm_all = [compute_phase_metrics(r["tgt_active"], pa_test[r["key"]]) for r in test_seqs]
        dec_test = {
            r["key"]: ev["decode_dual_threshold"](pa_test[r["key"]], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
            for r in test_seqs
        }
        for cohort_name, sub_recs in [("Test54_All", test_seqs)] + [(s, [r for r in test_seqs if r["subject"] == s]) for s in TEST_SUBJECTS]:
            if not sub_recs:
                continue
            s_rows, _ = evaluate_cohort_full(sub_recs, dec_test, ev["match_events_hungarian"], TOLERANCES_MS)
            for sr in s_rows:
                test54_rows.append({
                    "protocol": "Test54_Confirmatory",
                    "cohort": cohort_name,
                    "model": level,
                    "seed_or_ens": "deterministic",
                    "decoder": "Fixed_ConfigD",
                    "pearson_r": float(np.mean([m["pearson_r"] for m in pm_all])),
                    "phase_mae": float(np.mean([m["phase_mae"] for m in pm_all])),
                    **sr,
                })

    # L2 & L3-Causal trained on Dev6 across 5 seeds -> Test54 individual seeds + 5-seed ensemble
    for arch in ("L2", "L3_Causal"):
        seed_pa_test = {}
        seed_pa_dev_cal = {}
        for seed in seeds:
            model, sc, _ = train_neural_fold(arch, seed, dev_seqs, device, epochs=epochs)
            pa_test = {}
            for r in test_seqs:
                pf = predict_neural_batched(model, sc.transform(r["p2_vel"]).astype(np.float32), device)
                pa_test[r["key"]] = pf[r["v_start"] : r["v_end"]]
            seed_pa_test[seed] = pa_test

            dec_t = {
                r["key"]: ev["decode_dual_threshold"](pa_test[r["key"]], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
                for r in test_seqs
            }
            pm_t = [compute_phase_metrics(r["tgt_active"], pa_test[r["key"]]) for r in test_seqs]
            s_rows, _ = evaluate_cohort_full(test_seqs, dec_t, ev["match_events_hungarian"], TOLERANCES_MS)
            for sr in s_rows:
                test54_rows.append({
                    "protocol": "Test54_Confirmatory",
                    "cohort": "Test54_All",
                    "model": arch,
                    "seed_or_ens": f"seed_{seed}",
                    "decoder": "Fixed_ConfigD",
                    "pearson_r": float(np.mean([m["pearson_r"] for m in pm_t])),
                    "phase_mae": float(np.mean([m["phase_mae"] for m in pm_t])),
                    **sr,
                })

            # Keep Dev6 training active predictions from same model for frozen adaptive threshold fit
            pa_dev = {}
            for r in dev_seqs:
                pf = predict_neural_batched(model, sc.transform(r["p2_vel"]).astype(np.float32), device)
                pa_dev[r["key"]] = pf[r["v_start"] : r["v_end"]]
            seed_pa_dev_cal[seed] = pa_dev

        ens_test = {r["key"]: np.mean([seed_pa_test[s][r["key"]] for s in seeds], axis=0) for r in test_seqs}
        ens_dev_cal = {r["key"]: np.mean([seed_pa_dev_cal[s][r["key"]] for s in seeds], axis=0) for r in dev_seqs}
        cfg_adapt_dev = fit_causal_adaptive_params(dev_seqs, ens_dev_cal, ev["causal_trailing_sma"], ev["match_events_hungarian"], args.smoke_test)

        dec_ens_cfgd = {
            r["key"]: ev["decode_dual_threshold"](ens_test[r["key"]], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
            for r in test_seqs
        }
        dec_ens_adapt = {
            r["key"]: decode_causal_adaptive_hysteresis(
                ens_test[r["key"]], ev["causal_trailing_sma"], window_sma=5,
                window_b=cfg_adapt_dev["B"], alpha_hi=cfg_adapt_dev["alpha_hi"],
                alpha_lo=cfg_adapt_dev["alpha_lo"], min_span=cfg_adapt_dev["min_span"],
            )
            for r in test_seqs
        }

        for dec_name, d_map in [("Fixed_ConfigD", dec_ens_cfgd), ("Causal_Adaptive_Hyst", dec_ens_adapt)]:
            for cohort_name, sub_recs in [("Test54_All", test_seqs)] + [(s, [r for r in test_seqs if r["subject"] == s]) for s in TEST_SUBJECTS]:
                if not sub_recs:
                    continue
                pm_sub = [compute_phase_metrics(r["tgt_active"], ens_test[r["key"]]) for r in sub_recs]
                s_rows, _ = evaluate_cohort_full(sub_recs, d_map, ev["match_events_hungarian"], TOLERANCES_MS)
                for sr in s_rows:
                    test54_rows.append({
                        "protocol": "Test54_Confirmatory",
                        "cohort": cohort_name,
                        "model": arch,
                        "seed_or_ens": f"ensemble_{len(seeds)}seed",
                        "decoder": dec_name,
                        "pearson_r": float(np.mean([m["pearson_r"] for m in pm_sub])),
                        "phase_mae": float(np.mean([m["phase_mae"] for m in pm_sub])),
                        **sr,
                    })

    save_csv(os.path.join(args.out_dir, "b2_test54_confirmatory.csv"), test54_rows, args.repo_root)

    # ── PART 4: PROTOCOL 3 — FULL 8-SUBJECT LOSO SENSITIVITY (L2) ──────────────
    print("\n[Part 4] Full 8-Subject LOSO Sensitivity (L2 CausalGRU)...")
    full8_rows = []
    full8_seed_preds = {}
    for seed in seeds_loso8:
        pa_8 = {}
        for held_out in ALL_8_SUBJECTS:
            tr = [r for r in all_seqs if r["subject"] != held_out]
            ev_r = [r for r in all_seqs if r["subject"] == held_out]
            if not tr or not ev_r:
                continue
            model, sc, _ = train_neural_fold("L2", seed, tr, device, epochs=epochs)
            for r in ev_r:
                pf = predict_neural_batched(model, sc.transform(r["p2_vel"]).astype(np.float32), device)
                pa_8[r["key"]] = pf[r["v_start"] : r["v_end"]]
        full8_seed_preds[seed] = pa_8

    ens_8 = {r["key"]: np.mean([full8_seed_preds[s][r["key"]] for s in seeds_loso8], axis=0) for r in all_seqs}
    dec_8 = {
        r["key"]: ev["decode_dual_threshold"](ens_8[r["key"]], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
        for r in all_seqs
    }
    for cohort_name, sub_recs in [("All_8_Subjects", all_seqs)] + [(s, [r for r in all_seqs if r["subject"] == s]) for s in ALL_8_SUBJECTS]:
        if not sub_recs:
            continue
        pm_c = [compute_phase_metrics(r["tgt_active"], ens_8[r["key"]]) for r in sub_recs]
        s_rows, _ = evaluate_cohort_full(sub_recs, dec_8, ev["match_events_hungarian"], TOLERANCES_MS)
        for sr in s_rows:
            full8_rows.append({
                "protocol": "Full8_LOSO",
                "cohort": cohort_name,
                "model": "L2",
                "n_seeds": len(seeds_loso8),
                "pearson_r": float(np.mean([m["pearson_r"] for m in pm_c])),
                "phase_mae": float(np.mean([m["phase_mae"] for m in pm_c])),
                **sr,
            })

    save_csv(os.path.join(args.out_dir, "b2_full8_loso.csv"), full8_rows, args.repo_root)

    # ── PART 5: 18/18 CAUSALITY AUDIT & STREAMING LATENCY BENCHMARK ────────────
    print("\n[Part 5] Running End-to-End 18/18 Raw-Pose Causality Audit & Streaming Latency Benchmark...")
    audit_rows = run_end_to_end_causality_audit(dev_seqs, construct_rep_fn, ev["causal_trailing_sma"], device)
    save_csv(os.path.join(args.out_dir, "b2_causality_audit.csv"), audit_rows, args.repo_root)

    lat_rows = run_latency_benchmark(dev_seqs[0], device, smoke_test=args.smoke_test)
    save_csv(os.path.join(args.out_dir, "b2_streaming_latency_benchmark.csv"), lat_rows, args.repo_root)

    save_manifest(
        out_dir=args.out_dir,
        task_id="track_b2_multiseed_loso_latency",
        repo_root=args.repo_root,
        cli_args=vars(args),
        extra={
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "device": str(device),
            "seeds": seeds,
            "seeds_loso8": seeds_loso8,
            "epochs": epochs,
            "l2_params": l2_params,
            "l3_params": l3_params,
        },
    )
    print(f"\n[B2 COMPLETE] Total elapsed: {time.perf_counter() - t_start:.1f}s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ANTIC 2026 Track B2 Unified Multi-Seed & Latency Benchmark")
    p.add_argument("--root", default=DEFAULT_HPC_ROOT, help="Workspace root directory")
    p.add_argument("--repo-root", default=os.path.dirname(os.path.abspath(__file__)), help="Code repository root")
    p.add_argument("--fit3d-root", default=None, help="Path to v3_extracted/fit3d")
    p.add_argument("--out-dir", default=None, help="Output directory")
    p.add_argument("--epochs", type=int, default=100, help="Max epochs for L2/L3-Causal (with patience=10)")
    p.add_argument("--cpu", action="store_true", help="Force CPU execution")
    p.add_argument("--smoke-test", action="store_true", help="Fast 2-recording/2-epoch smoke verification")
    args = p.parse_args()
    if args.fit3d_root is None:
        args.fit3d_root = os.path.join(args.root, "v3_extracted", "fit3d")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.root, "outputs", "antic_revision_v1", "b2_multiseed")
    if args.smoke_test and not args.out_dir.rstrip("/\\").endswith("_smoke_test"):
        args.out_dir = os.path.join(args.out_dir, "_smoke_test")
    return args


if __name__ == "__main__":
    run_b2_multiseed(parse_args())
