#!/usr/bin/env python3
"""
ANTIC 2026 Major Revision — Task A4 (HPC):
Upstream 3D Skeletal Velocity-Based Causal Activity Gating for Uncropped &
Multi-Exercise Stitched Workouts.

Compares:
  - Gate_0_Ungated_ConfigD
  - Gate_1_DualVelocityEnergy (causal trailing RMS energy + fold-strict dual hysteresis)
  - Gate_2_CausalGRU_ActivityGate_Hyst (hidden_dim=32 over [v_P2, ||v_P2||_2] + causal hysteresis)
  - Gate_3_CausalGRU_Gate_Plus_AdaptiveHyst (Gate_2 + Track A3 causal adaptive phase hysteresis)

Evaluates on both:
  - Single Uncropped Recordings (162 Dev6 LOSO, 54 Held-Out Test)
  - Stitched Multi-Exercise Workouts with Inter-Set Rest (36 Dev6, 12 Test54)
And runs an 18/18 raw-pose end-to-end causality audit.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from rev_hpc_common import (
    DEV_SUBJECTS,
    FIT3D_FPS,
    TEST_SUBJECTS,
    TOLERANCES_FRAMES,
    TOLERANCES_MS,
    evaluate_cohort_full,
    extract_authoritative_p2,
    get_matched_pred_indices,
    load_authoritative_evaluator,
    load_authoritative_p2_fn,
    load_fit3d_sequences,
    save_csv,
    save_manifest,
)

K_CONTEXT = 40
DEFAULT_HPC_ROOT = os.environ.get("BCHA_ROOT", ".")


# ------------------------------------------------------------------------------
# 1. CAUSAL ACTIVITY GATE MODEL & FEATURE EXTRACTION
# ------------------------------------------------------------------------------
class CausalActivityGateGRU(nn.Module):
    """Strictly causal binary activity classifier over 52-dim [v_P2, ||v_P2||_2]."""

    def __init__(self, input_dim: int = 52, hidden_dim: int = 32):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_gate_features(p2_vel: np.ndarray) -> np.ndarray:
    """Append 1-dim L2 velocity magnitude ||v_P2(t)||_2 to 51-dim v_P2(t) -> [T, 52]."""
    speed = np.linalg.norm(p2_vel, axis=-1, keepdims=True)
    return np.concatenate([p2_vel, speed], axis=-1).astype(np.float32)


def compute_causal_velocity_energy(p2_vel: np.ndarray, causal_sma_fn, window: int = 25) -> np.ndarray:
    """Strictly causal RMS kinetic velocity energy E(t) = sqrt(SMA_w(||v_P2||_2^2))."""
    sq_norm = np.sum(p2_vel.astype(np.float64) ** 2, axis=-1)
    mean_sq = causal_sma_fn(sq_norm, window)
    return np.sqrt(np.maximum(mean_sq, 0.0))


def apply_causal_hysteresis_mask(signal: np.ndarray, tau_hi: float, tau_lo: float) -> np.ndarray:
    """Binary causal Schmitt trigger (1=active, 0=idle) without any future lookahead."""
    out = np.zeros(len(signal), dtype=np.int32)
    active = False
    for t in range(len(signal)):
        v = signal[t]
        if not active and v >= tau_hi:
            active = True
        elif active and v <= tau_lo:
            active = False
        out[t] = 1 if active else 0
    return out


# ------------------------------------------------------------------------------
# 2. CSV PREDICTION LOADER MATCHED BY EXACT SIGNATURE
# ------------------------------------------------------------------------------
def resolve_pred_csv(repo_root: str, hpc_root: str, candidates: list[str], explicit_path: str | None) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    for base in (hpc_root, repo_root):
        for rel in candidates:
            p = os.path.join(base, rel)
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(f"Could not locate prediction CSV among {candidates} under {hpc_root} or {repo_root}")


def load_predictions_by_signature(csv_path: str) -> dict[tuple, dict]:
    """Read prediction CSV and index recordings by unique signature (sub, ex, T, valid_sum)."""
    grouped = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            k = (row["subject_id"], row["recording_id"], row["exercise_id"])
            grouped[k].append((
                int(row["frame_index"]),
                float(row["predicted_phase"]),
                float(row["target_phase"]),
                float(row["valid_mask"]),
            ))

    by_sig = {}
    for (sub, rec_id, ex), rows in grouped.items():
        rows.sort(key=lambda x: x[0])
        T = len(rows)
        pred = np.array([x[1] for x in rows], dtype=np.float64)
        tgt = np.array([x[2] for x in rows], dtype=np.float64)
        mask = np.array([x[3] for x in rows], dtype=np.float64)
        sig = (sub, ex, T, int(np.sum(mask > 0)))
        if sig in by_sig:
            raise ValueError(f"Duplicate signature in {csv_path}: {sig}")
        by_sig[sig] = {"pred_full": pred, "tgt_full": tgt, "mask_full": mask, "rec_id": rec_id}
    return by_sig


def attach_predictions_to_seqs(seqs: list[dict], pred_by_sig: dict[tuple, dict], label: str) -> None:
    for r in seqs:
        sig = r["signature"]
        if sig not in pred_by_sig:
            raise KeyError(f"Sequence {sig} not found in {label} prediction CSV")
        item = pred_by_sig[sig]
        assert np.allclose(r["mask_full"], item["mask_full"], atol=1e-5), f"Mask mismatch on {sig}"
        r["pred_full"] = item["pred_full"]


# ------------------------------------------------------------------------------
# 3. STITCHED MULTI-EXERCISE WORKOUTS (WITH VELOCITY & PREDICTIONS)
# ------------------------------------------------------------------------------
def build_stitched_workouts_with_features(recs: list[dict], seed: int = 2026) -> list[dict]:
    """
    Construct realistic continuous multi-exercise workouts per subject,
    stitching active/idle recordings separated by sampled real inter-set idle segments.
    """
    rng = np.random.default_rng(seed)
    by_sub = defaultdict(list)
    for r in recs:
        by_sub[r["subject"]].append(r)

    idle_pool = []
    for r in recs:
        m = r["mask_full"]
        p2 = r["p2_vel"]
        pr = r["pred_full"]
        tg = r["tgt_full"]
        lead_len = int(r["v_start"])
        tail_start = int(r["v_end"])
        if lead_len >= 75:
            sl = slice(0, min(lead_len, 175))
            idle_pool.append((p2[sl], pr[sl], tg[sl], m[sl]))
        if (r["T_full"] - tail_start) >= 75:
            sl = slice(tail_start, min(r["T_full"], tail_start + 175))
            idle_pool.append((p2[sl], pr[sl], tg[sl], m[sl]))
    if not idle_pool:
        raise RuntimeError("No real idle segments available for workout stitching")

    stitched = []
    for sub in sorted(by_sub.keys()):
        sub_recs = sorted(by_sub[sub], key=lambda x: x["seq_id"])
        # Build up to 6 multi-exercise workouts (5 recs/workout in full, 2 recs/workout in smoke)
        chunk_size = 5 if len(sub_recs) >= 10 else max(2, len(sub_recs))
        n_workouts = min(6, max(1, len(sub_recs) // max(1, chunk_size - 1)))
        for w_idx in range(n_workouts):
            perm_idx = rng.permutation(len(sub_recs))[: min(chunk_size, len(sub_recs))]
            chunk = [sub_recs[int(i)] for i in perm_idx]

            p2_parts, pred_parts, tgt_parts, mask_parts, gt_full = [], [], [], [], []
            offset = 0
            for idx_c, c in enumerate(chunk):
                gt_full.extend([b + offset for b in c["gt_b_full"]])
                p2_parts.append(c["p2_vel"])
                pred_parts.append(c["pred_full"])
                tgt_parts.append(c["tgt_full"])
                mask_parts.append(c["mask_full"])
                offset += c["T_full"]

                if idx_c < len(chunk) - 1:
                    ip2, ipr, itg, imk = idle_pool[int(rng.integers(0, len(idle_pool)))]
                    p2_parts.append(ip2)
                    pred_parts.append(ipr)
                    tgt_parts.append(itg)
                    mask_parts.append(imk)
                    offset += len(ipr)

            p2_cat = np.concatenate(p2_parts, axis=0)
            pr_cat = np.concatenate(pred_parts, axis=0)
            tg_cat = np.concatenate(tgt_parts, axis=0)
            mk_cat = np.concatenate(mask_parts, axis=0)
            stitched.append({
                "key": (sub, f"workout_{w_idx + 1}", "stitched_multi"),
                "subject": sub,
                "seq_id": f"workout_{w_idx + 1}",
                "exercise": "stitched_multi",
                "T_full": int(len(pr_cat)),
                "p2_vel": p2_cat,
                "pred_full": pr_cat,
                "tgt_full": tg_cat,
                "mask_full": mk_cat,
                "gt_b_full": gt_full,
            })
    return stitched


# ------------------------------------------------------------------------------
# 4. PHASE DECODERS WITH GATE + CAUSAL ADAPTIVE HYSTERESIS
# ------------------------------------------------------------------------------
def compute_causal_rolling_quantiles_gated(
    ps: np.ndarray,
    gate_mask: np.ndarray | None,
    window_b: int = 250,
    q_lo: float = 0.05,
    q_hi: float = 0.95,
    warmup: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal rolling quantiles updated ONLY on active gated frames (when gate_mask is given),
    holding the running estimate across idle periods so rest frames do not corrupt phase quantiles.
    """
    from collections import deque

    n = len(ps)
    lo_out = np.zeros(n, dtype=np.float64)
    hi_out = np.zeros(n, dtype=np.float64)
    buf: deque[float] = deque(maxlen=window_b)
    last_lo, last_hi = 0.15, 0.85
    active_seen = 0

    for t in range(n):
        is_act = True if gate_mask is None else (gate_mask[t] > 0.5)
        if is_act:
            buf.append(float(ps[t]))
            active_seen += 1
            arr = np.fromiter(buf, dtype=np.float64, count=len(buf))
            raw_lo = float(np.quantile(arr, q_lo))
            raw_hi = float(np.quantile(arr, q_hi))
            beta = min(1.0, active_seen / float(max(1, warmup)))
            last_lo = (1.0 - beta) * 0.15 + beta * raw_lo
            last_hi = (1.0 - beta) * 0.85 + beta * raw_hi
        lo_out[t] = last_lo
        hi_out[t] = last_hi
    return lo_out, hi_out


def decode_gated_phase(
    p_raw: np.ndarray,
    causal_sma_fn,
    gate_mask: np.ndarray | None = None,
    window_sma: int = 5,
    adaptive: bool = False,
    adaptive_cfg: dict | None = None,
    tau_high: float = 0.65,
    tau_low: float = 0.35,
    min_gap: int = 10,
) -> list[int]:
    """Decode repetition resets from phase predictions gated by causal active mask."""
    ps = causal_sma_fn(p_raw, window_sma)
    n = len(ps)
    if adaptive:
        cfg = adaptive_cfg or {"B": 250, "alpha_hi": 0.65, "alpha_lo": 0.35, "min_span": 0.30}
        lo_b, hi_b = compute_causal_rolling_quantiles_gated(ps, gate_mask, window_b=cfg["B"])
        span = np.maximum(hi_b - lo_b, cfg["min_span"])
        th_arr = np.clip(lo_b + cfg["alpha_hi"] * span, 0.40, 0.85)
        tl_arr = np.clip(lo_b + cfg["alpha_lo"] * span, 0.15, np.minimum(0.50, th_arr - 0.10))
    else:
        th_arr = np.full(n, tau_high, dtype=np.float64)
        tl_arr = np.full(n, tau_low, dtype=np.float64)

    events, armed, last_t = [], False, -100
    for t in range(n):
        if gate_mask is not None and gate_mask[t] < 0.5:
            armed = False
            continue
        if ps[t] >= th_arr[t]:
            armed = True
        elif armed and ps[t] <= tl_arr[t]:
            if (t - last_t) >= min_gap:
                events.append(t)
                last_t = t
            armed = False
    return events


# ------------------------------------------------------------------------------
# 5. GATE TRAINING & FOLD-STRICT HYPERPARAMETER TUNING
# ------------------------------------------------------------------------------
def fit_gate1_velocity_hysteresis(train_recs: list[dict], causal_sma_fn, smoke_test: bool) -> tuple[float, float, float]:
    """Tune causal dual-threshold hysteresis on velocity energy E(t) strictly on train_recs."""
    energies = []
    masks = []
    for r in train_recs:
        energies.append(compute_causal_velocity_energy(r["p2_vel"], causal_sma_fn, window=25))
        masks.append((r["mask_full"] > 0).astype(np.int32))
    all_e = np.concatenate(energies)
    q_pts = [10, 20, 30, 40, 50, 60, 70] if not smoke_test else [20, 40, 60]
    cands = [float(np.percentile(all_e, q)) for q in q_pts]

    best_f1 = -1.0
    best_pair = (cands[len(cands) // 2], cands[0])
    for th in cands:
        for tl in cands:
            if tl > th:
                continue
            tp = fp = fn = 0
            for e_arr, y_t in zip(energies, masks):
                yp = apply_causal_hysteresis_mask(e_arr, th, tl)
                tp += int(np.sum((y_t == 1) & (yp == 1)))
                fp += int(np.sum((y_t == 0) & (yp == 1)))
                fn += int(np.sum((y_t == 1) & (yp == 0)))
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = f1
                best_pair = (th, tl)
    return best_pair[0], best_pair[1], best_f1


def predict_gate_gru_batched(
    model: CausalActivityGateGRU,
    feat_norm: np.ndarray,
    device: torch.device,
    causal_sma_fn,
    batch_size: int = 1024,
) -> np.ndarray:
    """Fast batched forward pass for CausalActivityGateGRU followed by causal trailing SMA-10."""
    T = feat_norm.shape[0]
    probs = np.zeros(T, dtype=np.float64)
    if T >= K_CONTEXT:
        wins = np.transpose(np.lib.stride_tricks.sliding_window_view(feat_norm, K_CONTEXT, axis=0), (0, 2, 1))
        wins_t = torch.from_numpy(np.ascontiguousarray(wins, dtype=np.float32))
        model.eval()
        logits = []
        with torch.no_grad():
            for i in range(0, wins_t.shape[0], batch_size):
                xb = wins_t[i : i + batch_size].to(device)
                logits.append(torch.sigmoid(model(xb)).cpu().numpy())
        probs[K_CONTEXT - 1 :] = np.concatenate(logits).astype(np.float64)
    return causal_sma_fn(probs, 10)


def train_gate2_gru_fold(
    train_recs: list[dict],
    device: torch.device,
    causal_sma_fn,
    epochs: int,
    seed: int = 42,
    batch_size: int = 256,
    smoke_test: bool = False,
) -> tuple[CausalActivityGateGRU, StandardScaler, tuple[float, float]]:
    """Train CausalActivityGateGRU (hidden=32, input=52) + causal hysteresis thresholds strictly on train_recs."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    feats_train = [build_gate_features(r["p2_vel"]) for r in train_recs]
    scaler = StandardScaler().fit(np.concatenate(feats_train, axis=0))

    inner_subs = sorted({r["subject"] for r in train_recs})
    val_sub = inner_subs[0]

    X_tr, Y_tr, X_va, Y_va = [], [], [], []
    for r, feat in zip(train_recs, feats_train):
        fn = scaler.transform(feat).astype(np.float32)
        T = fn.shape[0]
        if T < K_CONTEXT:
            continue
        wins = np.transpose(np.lib.stride_tricks.sliding_window_view(fn, K_CONTEXT, axis=0), (0, 2, 1))
        ys = (r["mask_full"][K_CONTEXT - 1 :] > 0).astype(np.float32)
        if r["subject"] == val_sub and len(inner_subs) > 1:
            X_va.append(wins)
            Y_va.append(ys)
        else:
            X_tr.append(wins)
            Y_tr.append(ys)

    X_tr_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(X_tr, axis=0), dtype=np.float32))
    Y_tr_t = torch.from_numpy(np.concatenate(Y_tr, axis=0))
    if X_va:
        X_va_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(X_va, axis=0), dtype=np.float32))
        Y_va_t = torch.from_numpy(np.concatenate(Y_va, axis=0))
    else:
        X_va_t, Y_va_t = X_tr_t[:128], Y_tr_t[:128]

    model = CausalActivityGateGRU(input_dim=52, hidden_dim=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience_ctr = 0
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(X_tr_t.shape[0])
        for i in range(0, X_tr_t.shape[0], batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr_t[idx].to(device, non_blocking=True)
            yb = Y_tr_t[idx].to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        vlosses = []
        with torch.no_grad():
            for i in range(0, X_va_t.shape[0], 1024):
                xv = X_va_t[i : i + 1024].to(device)
                yv = Y_va_t[i : i + 1024].to(device)
                vlosses.append(criterion(model(xv), yv).item() * len(xv))
        vloss = sum(vlosses) / max(1, X_va_t.shape[0])
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= 8:
                break

    model.load_state_dict(best_state)
    model.eval()

    # Tune gate hysteresis thresholds (tau_g_hi, tau_g_lo) on training subjects' predicted gate probabilities
    tr_probs = []
    tr_masks = []
    for r, feat in zip(train_recs, feats_train):
        fn = scaler.transform(feat).astype(np.float32)
        tr_probs.append(predict_gate_gru_batched(model, fn, device, causal_sma_fn))
        tr_masks.append((r["mask_full"] > 0).astype(np.int32))

    hi_grid = [0.45, 0.50, 0.55, 0.65] if not smoke_test else [0.50, 0.60]
    lo_grid = [0.25, 0.35, 0.45] if not smoke_test else [0.35, 0.45]
    best_f1 = -1.0
    best_hyst = (0.55, 0.35)
    for th in hi_grid:
        for tl in lo_grid:
            if tl > th:
                continue
            tp = fp = fn = 0
            for gp, yt in zip(tr_probs, tr_masks):
                yp = apply_causal_hysteresis_mask(gp, th, tl)
                tp += int(np.sum((yt == 1) & (yp == 1)))
                fp += int(np.sum((yt == 0) & (yp == 1)))
                fn += int(np.sum((yt == 1) & (yp == 0)))
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = f1
                best_hyst = (th, tl)
    return model, scaler, best_hyst


def fit_adaptive_phase_cfg_from_recs(train_recs: list[dict], causal_sma_fn, match_fn, smoke_test: bool) -> dict:
    """Tune adaptive phase hysteresis params strictly on train_recs active intervals."""
    b_grid = [150, 250, 400] if not smoke_test else [250]
    a_pairs = [(0.65, 0.35), (0.60, 0.35), (0.60, 0.40)] if not smoke_test else [(0.65, 0.35)]
    best_f1 = -1.0
    best_cfg = {"B": 250, "alpha_hi": 0.65, "alpha_lo": 0.35, "min_span": 0.30}
    for B in b_grid:
        for ah, al in a_pairs:
            cfg = {"B": B, "alpha_hi": ah, "alpha_lo": al, "min_span": 0.30}
            f1s = []
            for r in train_recs:
                p_act = r["pred_full"][r["v_start"] : r["v_end"]]
                ev = decode_gated_phase(p_act, causal_sma_fn, gate_mask=None, adaptive=True, adaptive_cfg=cfg)
                f1s.append(match_fn(r["gt_b_active"], ev, tol_frames=15)["f1"])
            mf1 = float(np.mean(f1s))
            if mf1 > best_f1:
                best_f1 = mf1
                best_cfg = cfg
    return best_cfg


# ------------------------------------------------------------------------------
# 6. UNCROPPED & STITCHED EVALUATION WITH IDLE FALSE-ALARM ACCOUNTING
# ------------------------------------------------------------------------------
def evaluate_gated_cohort(
    recs: list[dict],
    gate_masks: dict,
    preds_by_key: dict,
    match_fn,
    cohort: str,
    stream_type: str,
    gate_variant: str,
) -> list[dict]:
    tp_g = fp_g = fn_g = tn_g = total_idle_frames = 0
    for r in recs:
        y_t = (r["mask_full"] > 0).astype(int)
        y_p = (gate_masks[r["key"]] > 0.5).astype(int) if gate_masks is not None else np.ones_like(y_t)
        tp_g += int(np.sum((y_t == 1) & (y_p == 1)))
        fp_g += int(np.sum((y_t == 0) & (y_p == 1)))
        fn_g += int(np.sum((y_t == 1) & (y_p == 0)))
        tn_g += int(np.sum((y_t == 0) & (y_p == 0)))
        total_idle_frames += int(np.sum(r["mask_full"] == 0))

    idle_minutes = max(total_idle_frames / (FIT3D_FPS * 60.0), 1e-9)
    gate_acc = (tp_g + tn_g) / max(1, tp_g + tn_g + fp_g + fn_g)
    gate_f1 = (2.0 * tp_g) / max(1, 2 * tp_g + fp_g + fn_g)

    sum_rows, _ = evaluate_cohort_full(recs, preds_by_key, match_fn, TOLERANCES_MS, use_full_gt=True)
    out = []
    for sr in sum_rows:
        tol_f = TOLERANCES_FRAMES[sr["tolerance_ms"]]
        idle_spurious = active_spurious = 0
        for r in recs:
            pr_list = preds_by_key[r["key"]]
            res = match_fn(r["gt_b_full"], pr_list, tol_frames=tol_f)
            matched_idx = get_matched_pred_indices(r["gt_b_full"], pr_list, tol_frames=tol_f)
            assert len(matched_idx) == res["matched"]
            for idx_p, p in enumerate(pr_list):
                if idx_p not in matched_idx:
                    if r["mask_full"][p] == 0:
                        idle_spurious += 1
                    else:
                        active_spurious += 1
        assert idle_spurious + active_spurious == sr["spurious_events"]
        out.append({
            "cohort": cohort,
            "stream_type": stream_type,
            "gate_variant": gate_variant,
            "frame_gate_acc": gate_acc,
            "frame_gate_f1": gate_f1,
            "idle_minutes": idle_minutes,
            "idle_spurious": idle_spurious,
            "active_spurious": active_spurious,
            "idle_false_events_per_min": idle_spurious / idle_minutes,
            **sr,
        })
    return out


# ------------------------------------------------------------------------------
# 7. END-TO-END 18/18 RAW-POSE CAUSALITY AUDIT FOR GATE PIPELINE
# ------------------------------------------------------------------------------
def run_gate_causality_audit(
    recs: list[dict],
    construct_rep_fn,
    causal_sma_fn,
    device: torch.device,
) -> list[dict]:
    """Perturb raw COCO poses[t_cut+1:] and assert exact prefix invariance of P2, Gate_2, and decoded events."""
    sample_feats = np.concatenate([build_gate_features(r["p2_vel"]) for r in recs[:6]], axis=0)
    scaler = StandardScaler().fit(sample_feats)
    gate_model = CausalActivityGateGRU(input_dim=52, hidden_dim=32).to(device).eval()

    rng = np.random.default_rng(2026)
    dev_subs = sorted({r["subject"] for r in recs if r["subject"] in DEV_SUBJECTS})
    rows = []

    for sub in dev_subs:
        rec = next(r for r in recs if r["subject"] == sub)
        poses = rec["poses_coco"]
        T = poses.shape[0]
        base_p2 = extract_authoritative_p2(poses, construct_rep_fn, fps=FIT3D_FPS)["vel"]
        base_feat = scaler.transform(build_gate_features(base_p2)).astype(np.float32)
        base_prob = predict_gate_gru_batched(gate_model, base_feat, device, causal_sma_fn)
        base_mask = apply_causal_hysteresis_mask(base_prob, 0.55, 0.35)
        base_ev = decode_gated_phase(rec["pred_full"], causal_sma_fn, gate_mask=base_mask, adaptive=True)

        for frac in (0.25, 0.50, 0.75):
            t_cut = max(K_CONTEXT + 5, min(T - 5, int(T * frac)))
            pert_poses = poses.copy()
            pert_poses[t_cut + 1 :] += rng.normal(0.0, 2.0, size=pert_poses[t_cut + 1 :].shape).astype(np.float32)
            pert_p2 = extract_authoritative_p2(pert_poses, construct_rep_fn, fps=FIT3D_FPS)["vel"]
            pert_feat = scaler.transform(build_gate_features(pert_p2)).astype(np.float32)
            pert_prob = predict_gate_gru_batched(gate_model, pert_feat, device, causal_sma_fn)
            pert_mask = apply_causal_hysteresis_mask(pert_prob, 0.55, 0.35)

            pert_pred = rec["pred_full"].copy()
            pert_pred[t_cut + 1 :] = rng.uniform(0.0, 1.0, size=T - t_cut - 1)
            pert_ev = decode_gated_phase(pert_pred, causal_sma_fn, gate_mask=pert_mask, adaptive=True)

            prob_diff = float(np.max(np.abs(base_prob[: t_cut + 1] - pert_prob[: t_cut + 1])))
            mask_eq = bool(np.array_equal(base_mask[: t_cut + 1], pert_mask[: t_cut + 1]))
            ev_eq = ([e for e in base_ev if e <= t_cut] == [e for e in pert_ev if e <= t_cut])
            assert prob_diff < 1e-5 and mask_eq and ev_eq, f"Gate causality failed on {sub} frac={frac}"
            rows.append({
                "subject": sub,
                "cut_fraction": frac,
                "t_cut": t_cut,
                "T_full": T,
                "max_gate_prob_prefix_diff": prob_diff,
                "prefix_gate_mask_identical": int(mask_eq),
                "prefix_events_identical": int(ev_eq),
                "status": "PASS",
            })
    return rows


# ------------------------------------------------------------------------------
# 8. MAIN EXECUTION
# ------------------------------------------------------------------------------
def run_a4_velocity_gate(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[A4-HPC] Root={args.root} | Fit3D={args.fit3d_root} | Out={args.out_dir} | Device={device} | Smoke={args.smoke_test}")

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

    dev_csv = resolve_pred_csv(
        args.repo_root, args.root,
        ["artifacts/stage4_real/predictions/L2/L2_predictions.csv", "artifacts/stage4_real/L2/L2_predictions.csv"],
        args.dev_pred_csv,
    )
    test_csv = resolve_pred_csv(
        args.repo_root, args.root,
        ["artifacts/stage5_antic2026/test54_L2_predictions.csv"],
        args.test_pred_csv,
    )
    attach_predictions_to_seqs(dev_seqs, load_predictions_by_signature(dev_csv), "Dev6 L2")
    attach_predictions_to_seqs(test_seqs, load_predictions_by_signature(test_csv), "Test54 L2")
    print(f"[A4-HPC] Matched Dev6={len(dev_seqs)} and Test54={len(test_seqs)} predictions by signature.")

    dev_stitched = build_stitched_workouts_with_features(dev_seqs, seed=2026)
    test_stitched = build_stitched_workouts_with_features(test_seqs, seed=2027)
    print(f"[A4-HPC] Built stitched workouts: Dev6={len(dev_stitched)}, Test54={len(test_stitched)}")

    epochs = 2 if args.smoke_test else args.epochs
    fold_hp_rows = []

    # ── DEV6 6-FOLD LOSO GATING ───────────────────────────────────────────────
    dev_gate_masks_single = {"Gate_1_DualVelocityEnergy": {}, "Gate_2_CausalGRU_Hyst": {}}
    dev_gate_masks_stitch = {"Gate_1_DualVelocityEnergy": {}, "Gate_2_CausalGRU_Hyst": {}}
    dev_adapt_cfg_by_sub = {}

    for held_out in DEV_SUBJECTS:
        tr = [r for r in dev_seqs if r["subject"] != held_out]
        ev_single = [r for r in dev_seqs if r["subject"] == held_out]
        ev_stitch = [r for r in dev_stitched if r["subject"] == held_out]
        if not tr or not ev_single:
            continue

        th_e, tl_e, f1_e_tr = fit_gate1_velocity_hysteresis(tr, ev["causal_trailing_sma"], args.smoke_test)
        gru_model, gru_sc, (th_g, tl_g) = train_gate2_gru_fold(
            tr, device, ev["causal_trailing_sma"], epochs=epochs, seed=42, smoke_test=args.smoke_test
        )
        adapt_cfg = fit_adaptive_phase_cfg_from_recs(tr, ev["causal_trailing_sma"], ev["match_events_hungarian"], args.smoke_test)
        dev_adapt_cfg_by_sub[held_out] = adapt_cfg

        fold_hp_rows.append({
            "split": "Dev6_LOSO",
            "held_out_subject": held_out,
            "gate1_tau_E_hi": th_e,
            "gate1_tau_E_lo": tl_e,
            "gate1_train_f1": f1_e_tr,
            "gate2_params": gru_model.count_params(),
            "gate2_tau_hi": th_g,
            "gate2_tau_lo": tl_g,
            "adapt_B": adapt_cfg["B"],
            "adapt_alpha_hi": adapt_cfg["alpha_hi"],
            "adapt_alpha_lo": adapt_cfg["alpha_lo"],
        })

        for r in ev_single:
            e_arr = compute_causal_velocity_energy(r["p2_vel"], ev["causal_trailing_sma"], window=25)
            dev_gate_masks_single["Gate_1_DualVelocityEnergy"][r["key"]] = apply_causal_hysteresis_mask(e_arr, th_e, tl_e)
            fn = gru_sc.transform(build_gate_features(r["p2_vel"])).astype(np.float32)
            gp = predict_gate_gru_batched(gru_model, fn, device, ev["causal_trailing_sma"])
            dev_gate_masks_single["Gate_2_CausalGRU_Hyst"][r["key"]] = apply_causal_hysteresis_mask(gp, th_g, tl_g)

        for r in ev_stitch:
            e_arr = compute_causal_velocity_energy(r["p2_vel"], ev["causal_trailing_sma"], window=25)
            dev_gate_masks_stitch["Gate_1_DualVelocityEnergy"][r["key"]] = apply_causal_hysteresis_mask(e_arr, th_e, tl_e)
            fn = gru_sc.transform(build_gate_features(r["p2_vel"])).astype(np.float32)
            gp = predict_gate_gru_batched(gru_model, fn, device, ev["causal_trailing_sma"])
            dev_gate_masks_stitch["Gate_2_CausalGRU_Hyst"][r["key"]] = apply_causal_hysteresis_mask(gp, th_g, tl_g)

    def decode_regime(recs_sub: list[dict], g_masks_map: dict, regime: str, is_dev: bool, test_adapt_cfg: dict | None = None) -> tuple[dict | None, dict]:
        if regime == "Gate_0_Ungated_ConfigD":
            return None, {
                r["key"]: decode_gated_phase(r["pred_full"], ev["causal_trailing_sma"], gate_mask=None, adaptive=False)
                for r in recs_sub
            }
        if regime == "Gate_1_DualVelocityEnergy":
            gm = g_masks_map["Gate_1_DualVelocityEnergy"]
            return gm, {
                r["key"]: decode_gated_phase(r["pred_full"], ev["causal_trailing_sma"], gate_mask=gm[r["key"]], adaptive=False)
                for r in recs_sub
            }
        if regime == "Gate_2_CausalGRU_ActivityGate_Hyst":
            gm = g_masks_map["Gate_2_CausalGRU_Hyst"]
            return gm, {
                r["key"]: decode_gated_phase(r["pred_full"], ev["causal_trailing_sma"], gate_mask=gm[r["key"]], adaptive=False)
                for r in recs_sub
            }
        if regime == "Gate_3_CausalGRU_Gate_Plus_AdaptiveHyst":
            gm = g_masks_map["Gate_2_CausalGRU_Hyst"]
            preds = {}
            for r in recs_sub:
                cfg = dev_adapt_cfg_by_sub[r["subject"]] if is_dev else test_adapt_cfg
                preds[r["key"]] = decode_gated_phase(
                    r["pred_full"], ev["causal_trailing_sma"], gate_mask=gm[r["key"]], adaptive=True, adaptive_cfg=cfg
                )
            return gm, preds
        raise ValueError(regime)

    regimes = [
        "Gate_0_Ungated_ConfigD",
        "Gate_1_DualVelocityEnergy",
        "Gate_2_CausalGRU_ActivityGate_Hyst",
        "Gate_3_CausalGRU_Gate_Plus_AdaptiveHyst",
    ]
    dev_rows = []
    for stype, recs_sub, gmap in [
        ("Single_Uncropped", dev_seqs, dev_gate_masks_single),
        ("Stitched_MultiExercise", dev_stitched, dev_gate_masks_stitch),
    ]:
        for reg in regimes:
            gm, pr = decode_regime(recs_sub, gmap, reg, is_dev=True)
            dev_rows.extend(evaluate_gated_cohort(recs_sub, gm, pr, ev["match_events_hungarian"], "Dev6_LOSO", stype, reg))

    save_csv(os.path.join(args.out_dir, "a4_dev6_uncropped_stitched_gates.csv"), dev_rows, args.repo_root)

    # ── TEST54 FROZEN FROM ALL 6 DEV SUBJECTS ─────────────────────────────────
    th_e_t, tl_e_t, f1_e_dev = fit_gate1_velocity_hysteresis(dev_seqs, ev["causal_trailing_sma"], args.smoke_test)
    gru_dev, sc_dev, (th_g_t, tl_g_t) = train_gate2_gru_fold(
        dev_seqs, device, ev["causal_trailing_sma"], epochs=epochs, seed=42, smoke_test=args.smoke_test
    )
    adapt_dev = fit_adaptive_phase_cfg_from_recs(dev_seqs, ev["causal_trailing_sma"], ev["match_events_hungarian"], args.smoke_test)
    fold_hp_rows.append({
        "split": "Test54_FrozenFromDev6",
        "held_out_subject": "fit3d_s05+fit3d_s09",
        "gate1_tau_E_hi": th_e_t,
        "gate1_tau_E_lo": tl_e_t,
        "gate1_train_f1": f1_e_dev,
        "gate2_params": gru_dev.count_params(),
        "gate2_tau_hi": th_g_t,
        "gate2_tau_lo": tl_g_t,
        "adapt_B": adapt_dev["B"],
        "adapt_alpha_hi": adapt_dev["alpha_hi"],
        "adapt_alpha_lo": adapt_dev["alpha_lo"],
    })
    save_csv(os.path.join(args.out_dir, "a4_fold_gate_hyperparameters.csv"), fold_hp_rows, args.repo_root)

    test_gate_masks_single = {"Gate_1_DualVelocityEnergy": {}, "Gate_2_CausalGRU_Hyst": {}}
    test_gate_masks_stitch = {"Gate_1_DualVelocityEnergy": {}, "Gate_2_CausalGRU_Hyst": {}}
    for r in test_seqs:
        e_arr = compute_causal_velocity_energy(r["p2_vel"], ev["causal_trailing_sma"], window=25)
        test_gate_masks_single["Gate_1_DualVelocityEnergy"][r["key"]] = apply_causal_hysteresis_mask(e_arr, th_e_t, tl_e_t)
        gp = predict_gate_gru_batched(gru_dev, sc_dev.transform(build_gate_features(r["p2_vel"])).astype(np.float32), device, ev["causal_trailing_sma"])
        test_gate_masks_single["Gate_2_CausalGRU_Hyst"][r["key"]] = apply_causal_hysteresis_mask(gp, th_g_t, tl_g_t)
    for r in test_stitched:
        e_arr = compute_causal_velocity_energy(r["p2_vel"], ev["causal_trailing_sma"], window=25)
        test_gate_masks_stitch["Gate_1_DualVelocityEnergy"][r["key"]] = apply_causal_hysteresis_mask(e_arr, th_e_t, tl_e_t)
        gp = predict_gate_gru_batched(gru_dev, sc_dev.transform(build_gate_features(r["p2_vel"])).astype(np.float32), device, ev["causal_trailing_sma"])
        test_gate_masks_stitch["Gate_2_CausalGRU_Hyst"][r["key"]] = apply_causal_hysteresis_mask(gp, th_g_t, tl_g_t)

    test_rows = []
    for stype, recs_sub, gmap in [
        ("Single_Uncropped", test_seqs, test_gate_masks_single),
        ("Stitched_MultiExercise", test_stitched, test_gate_masks_stitch),
    ]:
        for reg in regimes:
            gm, pr = decode_regime(recs_sub, gmap, reg, is_dev=False, test_adapt_cfg=adapt_dev)
            test_rows.extend(evaluate_gated_cohort(recs_sub, gm, pr, ev["match_events_hungarian"], "Test54_Frozen", stype, reg))
            # Separate per-subject breakdown on single uncropped Test54
            if stype == "Single_Uncropped":
                for sub in TEST_SUBJECTS:
                    sub_recs = [r for r in recs_sub if r["subject"] == sub]
                    if not sub_recs:
                        continue
                    test_rows.extend(evaluate_gated_cohort(sub_recs, gm, pr, ev["match_events_hungarian"], sub, stype, reg))

    save_csv(os.path.join(args.out_dir, "a4_test54_uncropped_stitched_gates.csv"), test_rows, args.repo_root)

    # ── 18/18 END-TO-END RAW-POSE CAUSALITY AUDIT ─────────────────────────────
    audit_rows = run_gate_causality_audit(dev_seqs, construct_rep_fn, ev["causal_trailing_sma"], device)
    save_csv(os.path.join(args.out_dir, "a4_causality_audit.csv"), audit_rows, args.repo_root)

    save_manifest(
        out_dir=args.out_dir,
        task_id="track_a4_velocity_activity_gate",
        repo_root=args.repo_root,
        cli_args=vars(args),
        extra={
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "device": str(device),
            "dev_pred_csv": dev_csv,
            "test_pred_csv": test_csv,
            "epochs": epochs,
        },
    )
    print(f"\n[A4-HPC COMPLETE] Total elapsed: {time.perf_counter() - t0:.1f}s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ANTIC 2026 Task A4 Upstream Velocity Activity Gate (HPC)")
    p.add_argument("--root", default=DEFAULT_HPC_ROOT, help="Workspace root directory")
    p.add_argument("--repo-root", default=os.path.dirname(os.path.abspath(__file__)), help="Code repository root")
    p.add_argument("--fit3d-root", default=None, help="Path to v3_extracted/fit3d")
    p.add_argument("--out-dir", default=None, help="Output directory")
    p.add_argument("--dev-pred-csv", default=None, help="Optional explicit Dev6 L2 prediction CSV path")
    p.add_argument("--test-pred-csv", default=None, help="Optional explicit Test54 L2 prediction CSV path")
    p.add_argument("--epochs", type=int, default=20, help="Max epochs for CausalActivityGateGRU")
    p.add_argument("--cpu", action="store_true", help="Force CPU execution")
    p.add_argument("--smoke-test", action="store_true", help="Fast end-to-end smoke check")
    args = p.parse_args()
    if args.fit3d_root is None:
        args.fit3d_root = os.path.join(args.root, "v3_extracted", "fit3d")
    if args.out_dir is None:
        args.out_dir = os.path.join(args.root, "outputs", "antic_revision_v1", "a4_velocity_gate")
    if args.smoke_test and not args.out_dir.rstrip("/\\").endswith("_smoke_test"):
        args.out_dir = os.path.join(args.out_dir, "_smoke_test")
    return args


if __name__ == "__main__":
    run_a4_velocity_gate(parse_args())
