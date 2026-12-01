#!/usr/bin/env python3
"""
ANTIC 2026 Major Revision — SCRIPT 1 (HPC CPU): Missing Baselines (Track B1)
=============================================================================
Evaluates on the exact same 216 Fit3D recordings (Dev6=162, Test54=54) and
authoritative body-centric P2 features:
  1. Causal_Kinematic_Peak (is_causal=True, zero neural network):
     - 1a: Causal_PCA1_HystPeak (exercise-agnostic top-1 PCA on train q_body)
     - 1b: Causal_SpeedEnergy_HystPeak (||v_P2(t)||_2)
     - 1c: Causal_PCA1_ExCond_HystPeak (per-exercise PCA1 upper bound)
     Includes 18/18 end-to-end raw-pose future-perturbation causality audit.
  2. AIFit_Offline_Segmentation (is_causal=False, non-causal Fit3D reference):
     - Stage 1: Self-similarity lag period estimation (tau* in [30, 400] frames)
     - Stage 2: Constrained DP sequential boundary refinement (±25% tempo warp)
     Evaluated on both active-cropped and full uncropped sequences.

Usage:
  python run_rev_b1_baselines_hpc.py --smoke-test
  python run_rev_b1_baselines_hpc.py --root . --fit3d-root /path/to/fit3d
"""

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rev_hpc_common import (
    DEV_SUBJECTS,
    TEST_SUBJECTS,
    TOLERANCES_MS,
    evaluate_cohort_full,
    extract_authoritative_p2,
    load_authoritative_evaluator,
    load_authoritative_p2_fn,
    load_fit3d_sequences,
    save_csv,
    save_manifest,
)

RNG_SEED = 42


def fit_pca1(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit top-1 principal axis strictly on training frames [N, D]."""
    mu = np.mean(X, axis=0, dtype=np.float64)
    xc = X.astype(np.float64) - mu
    cov = (xc.T @ xc) / max(1, len(X) - 1)
    vals, vecs = np.linalg.eigh(cov)
    w = vecs[:, -1].astype(np.float64)
    return mu, w


def causal_rolling_norm(sig: np.ndarray, window_b: int = 200) -> np.ndarray:
    """Strictly causal rolling [q05, q95] normalization over [max(0, t-B+1):t+1]."""
    s = pd.Series(sig, dtype=np.float64)
    q_lo = s.rolling(window=window_b, min_periods=1).quantile(0.05).to_numpy(dtype=np.float64)
    q_hi = s.rolling(window=window_b, min_periods=1).quantile(0.95).to_numpy(dtype=np.float64)
    span = np.maximum(q_hi - q_lo, 1e-4)
    return np.clip((sig - q_lo) / span, 0.0, 1.0)


def causal_hyst_decode(sig_norm: np.ndarray, th: float, tl: float, min_gap: int = 10) -> list[int]:
    """Vectorized fast dual-threshold falling-edge hysteresis (matches decode_dual_threshold)."""
    high_m = sig_norm >= th
    low_m = sig_norm <= tl
    nz = np.flatnonzero(high_m | low_m)
    events, armed, last_t = [], False, -100
    for t in nz.tolist():
        if high_m[t]:
            armed = True
        elif armed:
            if (t - last_t) >= min_gap:
                events.append(t)
                last_t = t
            armed = False
    return events


def run_causal_pca1_pipeline(
    q_body: np.ndarray, mu: np.ndarray, w: np.ndarray, pol: float,
    w_sma: int, w_b: int, th: float, tl: float, min_gap: int,
    causal_sma_fn,
) -> tuple[np.ndarray, list[int]]:
    z = pol * ((q_body.astype(np.float64) - mu) @ w)
    z_s = causal_sma_fn(z, w_sma)
    z_n = causal_rolling_norm(z_s, window_b=w_b)
    ev = causal_hyst_decode(z_n, th=th, tl=tl, min_gap=min_gap)
    return z_n, ev


def run_causal_speed_pipeline(
    v_p2: np.ndarray, w_sma: int, w_b: int, th: float, tl: float, min_gap: int,
    causal_sma_fn,
) -> tuple[np.ndarray, list[int]]:
    spd = np.linalg.norm(v_p2.astype(np.float64), axis=-1)
    s_s = causal_sma_fn(spd, w_sma)
    s_n = causal_rolling_norm(s_s, window_b=w_b)
    ev = causal_hyst_decode(s_n, th=th, tl=tl, min_gap=min_gap)
    return s_n, ev


def tune_pca1_params(train_recs: list[dict], mu: np.ndarray, w: np.ndarray, causal_sma_fn, match_fn, smoke_test: bool) -> dict:
    pol_grid = [1.0, -1.0]
    w_grid = [5, 10] if not smoke_test else [5]
    b_grid = [150, 300] if not smoke_test else [200]
    th_tl_grid = [(0.65, 0.35), (0.60, 0.40), (0.70, 0.30)] if not smoke_test else [(0.65, 0.35)]
    mg_grid = [10, 20] if not smoke_test else [10]

    # Precompute projected SMAs
    best_f1 = -1.0
    best_cfg = None
    for pol in pol_grid:
        for ws in w_grid:
            sma_map = {
                r["key"]: causal_sma_fn(pol * ((r["p2_pos"][r["v_start"]:r["v_end"]].astype(np.float64) - mu) @ w), ws)
                for r in train_recs
            }
            for wb in b_grid:
                norm_map = {k: causal_rolling_norm(v, wb) for k, v in sma_map.items()}
                for th, tl in th_tl_grid:
                    for mg in mg_grid:
                        f1s = [
                            match_fn(r["gt_b_active"], causal_hyst_decode(norm_map[r["key"]], th, tl, mg), 15)["f1"]
                            for r in train_recs
                        ]
                        mf1 = float(np.mean(f1s))
                        if mf1 > best_f1:
                            best_f1 = mf1
                            best_cfg = {"pol": pol, "w_sma": ws, "w_b": wb, "th": th, "tl": tl, "min_gap": mg, "train_f1": mf1}
    return best_cfg


def tune_speed_params(train_recs: list[dict], causal_sma_fn, match_fn, smoke_test: bool) -> dict:
    w_grid = [5, 10, 15] if not smoke_test else [5]
    b_grid = [150, 300] if not smoke_test else [200]
    th_tl_grid = [(0.65, 0.35), (0.60, 0.40), (0.70, 0.30)] if not smoke_test else [(0.65, 0.35)]
    mg_grid = [10, 20, 30] if not smoke_test else [20]

    best_f1 = -1.0
    best_cfg = None
    for ws in w_grid:
        sma_map = {
            r["key"]: causal_sma_fn(np.linalg.norm(r["p2_vel"][r["v_start"]:r["v_end"]].astype(np.float64), axis=-1), ws)
            for r in train_recs
        }
        for wb in b_grid:
            norm_map = {k: causal_rolling_norm(v, wb) for k, v in sma_map.items()}
            for th, tl in th_tl_grid:
                for mg in mg_grid:
                    f1s = [
                        match_fn(r["gt_b_active"], causal_hyst_decode(norm_map[r["key"]], th, tl, mg), 15)["f1"]
                        for r in train_recs
                    ]
                    mf1 = float(np.mean(f1s))
                    if mf1 > best_f1:
                        best_f1 = mf1
                        best_cfg = {"w_sma": ws, "w_b": wb, "th": th, "tl": tl, "min_gap": mg, "train_f1": mf1}
    return best_cfg


# ------------------------------------------------------------------------------
# AIFit-style Offline Non-Causal Baseline (Fieraru et al., CVPR 2021)
# ------------------------------------------------------------------------------
def compute_self_similarity_matrix(q_body: np.ndarray) -> np.ndarray:
    """Pairwise L2 pose distance matrix [T, T]."""
    x = q_body.astype(np.float64)
    sq = np.sum(x * x, axis=1, keepdims=True)
    d2 = np.maximum(0.0, sq + sq.T - 2.0 * (x @ x.T))
    return np.sqrt(d2)


def estimate_aifit_period(D: np.ndarray, tau_min: int = 30, tau_max: int = 400, alpha_period: float = 0.30) -> int:
    """
    Stage 1 (Offline Period Estimation):
    Compute mean self-similarity lag curve d_lag(tau) = mean_t D[t, t+tau]
    for tau in [tau_min, tau_max], then select the first prominent local minimum
    below min_d + alpha_period * (median_d - min_d) to avoid harmonic doubling.
    """
    T = D.shape[0]
    hi = min(tau_max, max(tau_min + 5, T // 2))
    lo = min(tau_min, hi - 1)
    lags = np.arange(lo, hi + 1)
    d_lag = np.array([float(np.mean(np.diag(D, k=int(tau)))) for tau in lags], dtype=np.float64)

    min_d = float(np.min(d_lag))
    med_d = float(np.median(d_lag))
    thresh = min_d + alpha_period * max(med_d - min_d, 1e-6)

    for idx in range(1, len(d_lag) - 1):
        if d_lag[idx] <= d_lag[idx - 1] and d_lag[idx] <= d_lag[idx + 1] and d_lag[idx] <= thresh:
            return int(lags[idx])
    return int(lags[int(np.argmin(d_lag))])


def aifit_dp_segmentation(
    D: np.ndarray,
    tau_star: int,
    warp: float = 0.25,
    lam_tempo: float = 1.0,
    reward_scale: float = 1.0,
    cropped: bool = True,
) -> list[int]:
    """
    Stage 2 (Constrained DP Boundary Refinement, Offline/Non-Causal):
    Finds boundary sequence b_0 < b_1 < ... < b_K minimizing cumulative self-similarity
    mismatch D[b_{k-1}, b_k] + tempo deviation penalty - boundary reward.
    """
    T = D.shape[0]
    l_min = max(15, int(round((1.0 - warp) * tau_star)))
    l_max = max(l_min + 2, int(round((1.0 + warp) * tau_star)))
    if T <= l_min + 2:
        return []

    med_dist = float(np.median(D))
    reward = reward_scale * max(med_dist, 1e-4)

    dp = np.full(T, 1e12, dtype=np.float64)
    prev = np.full(T, -1, dtype=np.int64)

    if cropped:
        dp[0] = 0.0
        start_range = range(l_min, T)
    else:
        # Allow starting at any frame with small prefix regularization (offline uncropped)
        dp[: T - l_min] = 0.0
        start_range = range(l_min, T)

    for j in start_range:
        i_lo = max(0, j - l_max)
        i_hi = j - l_min + 1
        if i_hi <= i_lo:
            continue
        cand_i = np.arange(i_lo, i_hi)
        lengths = (j - cand_i).astype(np.float64)
        tempo_pen = lam_tempo * med_dist * (((lengths - float(tau_star)) / max(float(tau_star), 1.0)) ** 2)
        step_cost = D[cand_i, j] + tempo_pen - reward
        totals = dp[cand_i] + step_cost
        best_rel = int(np.argmin(totals))
        if totals[best_rel] < dp[j]:
            dp[j] = totals[best_rel]
            prev[j] = int(cand_i[best_rel])

    if cropped:
        # Anchor end near T-1 (within last l_min frames or exact T-1)
        end_cand = int(np.argmin(dp[max(0, T - l_min) : T])) + max(0, T - l_min)
        if prev[end_cand] == -1:
            end_cand = T - 1
    else:
        end_cand = int(np.argmin(dp))

    chain = []
    cur = end_cand
    while cur >= 0 and prev[cur] != -1:
        chain.append(int(cur))
        cur = int(prev[cur])
    chain.reverse()

    if cropped:
        # On active-cropped [0, T_act), internal boundaries exclude terminal cessation near T_act-1
        return [b for b in chain[:-1] if b >= 10] if len(chain) >= 2 else []
    # On uncropped full stream, emit completion boundaries b_1..b_K
    return [b for b in chain if b >= 10]


def precompute_aifit_ssm(recs: list[dict], cropped: bool) -> dict:
    ssms = {}
    for r in recs:
        q = r["p2_pos"][r["v_start"] : r["v_end"]] if cropped else r["p2_pos"]
        ssms[r["key"]] = compute_self_similarity_matrix(q)
    return ssms


def tune_aifit_params(train_recs: list[dict], ssms: dict, cropped: bool, match_fn, smoke_test: bool) -> dict:
    alpha_grid = [0.20, 0.35] if not smoke_test else [0.30]
    lam_grid = [0.5, 1.5] if not smoke_test else [1.0]
    rew_grid = [0.8, 1.1, 1.4] if not smoke_test else [1.0]

    best_f1 = -1.0
    best_cfg = None
    for ap in alpha_grid:
        tau_map = {r["key"]: estimate_aifit_period(ssms[r["key"]], alpha_period=ap) for r in train_recs}
        for lam in lam_grid:
            for rew in rew_grid:
                f1s = []
                for r in train_recs:
                    gt = r["gt_b_active"] if cropped else r["gt_b_full"]
                    ev = aifit_dp_segmentation(ssms[r["key"]], tau_map[r["key"]], warp=0.25, lam_tempo=lam, reward_scale=rew, cropped=cropped)
                    f1s.append(match_fn(gt, ev, 15)["f1"])
                mf1 = float(np.mean(f1s))
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_cfg = {"alpha_period": ap, "lam_tempo": lam, "reward_scale": rew, "train_f1": mf1}
    return best_cfg


def main():
    parser = argparse.ArgumentParser(description="Track B1: Missing Baselines (Causal Kinematic Peak & Offline AIFit)")
    parser.add_argument("--root", type=str, default=os.environ.get("BCHA_ROOT", "."), help="Workspace root")
    parser.add_argument("--fit3d-root", type=str, default=None, help="Explicit Fit3D dataset path")
    parser.add_argument("--out-dir", type=str, default=None, help="Explicit output directory")
    parser.add_argument("--smoke-test", action="store_true", help="Fast E2E check on 4 subjects / ~8 recs")
    args = parser.parse_args()

    t0 = time.time()
    root_dir = os.path.abspath(args.root)
    fit3d_root = args.fit3d_root or os.path.join(root_dir, "v3_extracted", "fit3d")
    out_dir = args.out_dir or os.path.join(root_dir, "outputs", "antic_revision_v1", "b1_baselines")
    if args.smoke_test:
        out_dir = os.path.join(out_dir, "_smoke_test")
    os.makedirs(out_dir, exist_ok=True)

    eval_fns = load_authoritative_evaluator(root_dir)
    causal_sma_fn = eval_fns["causal_trailing_sma"]
    extract_gt_fn = eval_fns["extract_ground_truth_boundaries"]
    match_fn = eval_fns["match_events_hungarian"]
    construct_rep_fn = load_authoritative_p2_fn(root_dir)

    print(f"Loading Fit3D dataset from {fit3d_root} (smoke_test={args.smoke_test})...", flush=True)
    all_seqs = load_fit3d_sequences(fit3d_root, root_dir, extract_gt_fn, construct_rep_fn, smoke_test=args.smoke_test)
    dev_seqs = [s for s in all_seqs if s["subject"] in DEV_SUBJECTS]
    test_seqs = [s for s in all_seqs if s["subject"] in TEST_SUBJECTS]
    print(f"Loaded Dev={len(dev_seqs)} recs, Test={len(test_seqs)} recs.", flush=True)

    # ── 1. End-to-End 18/18 Raw-Pose Future-Perturbation Causality Audit ──
    print("\n[CAUSALITY AUDIT] Testing Causal_PCA1_HystPeak & Causal_SpeedEnergy_HystPeak...", flush=True)
    rng = np.random.default_rng(RNG_SEED)
    dev_subs = sorted({s["subject"] for s in dev_seqs})
    mu_aud, w_aud = fit_pca1(np.concatenate([s["p2_pos"][s["v_start"] : s["v_end"]] for s in dev_seqs]))
    causality_rows = []

    for sub in dev_subs:
        seq = next(s for s in dev_seqs if s["subject"] == sub)
        poses = seq["poses_coco"]
        n = poses.shape[0]
        p2_base = extract_authoritative_p2(poses, construct_rep_fn)
        z_b, ev_pca_b = run_causal_pca1_pipeline(p2_base["pos"], mu_aud, w_aud, 1.0, 5, 200, 0.65, 0.35, 10, causal_sma_fn)
        s_b, ev_spd_b = run_causal_speed_pipeline(p2_base["vel"], 5, 200, 0.65, 0.35, 10, causal_sma_fn)

        for frac in (0.25, 0.50, 0.75):
            t_cut = max(10, min(n - 3, int(n * frac)))
            poses_pert = poses.copy()
            poses_pert[t_cut + 1 :] += rng.normal(0.0, 0.5, size=poses_pert[t_cut + 1 :].shape).astype(np.float32)
            p2_pert = extract_authoritative_p2(poses_pert, construct_rep_fn)
            z_p, ev_pca_p = run_causal_pca1_pipeline(p2_pert["pos"], mu_aud, w_aud, 1.0, 5, 200, 0.65, 0.35, 10, causal_sma_fn)
            s_p, ev_spd_p = run_causal_speed_pipeline(p2_pert["vel"], 5, 200, 0.65, 0.35, 10, causal_sma_fn)

            diff_pca = float(np.max(np.abs(z_b[: t_cut + 1] - z_p[: t_cut + 1])))
            diff_spd = float(np.max(np.abs(s_b[: t_cut + 1] - s_p[: t_cut + 1])))
            ev_ok = (
                [e for e in ev_pca_b if e <= t_cut] == [e for e in ev_pca_p if e <= t_cut]
                and [e for e in ev_spd_b if e <= t_cut] == [e for e in ev_spd_p if e <= t_cut]
            )
            max_diff = max(diff_pca, diff_spd)
            assert max_diff == 0.0 and ev_ok, f"B1 Causality failed for {sub} at t={t_cut}: diff={max_diff}"
            causality_rows.append({
                "subject_id": sub,
                "recording_id": seq["seq_id"],
                "t_cut": t_cut,
                "diff_pca1": diff_pca,
                "diff_speed_energy": diff_spd,
                "events_prefix_identical": ev_ok,
                "passed": "PASS",
            })
    save_csv(os.path.join(out_dir, "b1_causality_audit.csv"), causality_rows, root_dir)

    # ── 2. Run Causal Baselines (1a, 1b, 1c) + AIFit Offline (Cropped & Uncropped) ──
    preds_dev = defaultdict(dict)
    preds_test = defaultdict(dict)

    print("\n[A] Running Causal_Kinematic_Peak variants (Dev LOSO + Frozen Test54)...", flush=True)
    for held_sub in dev_subs:
        tr = [s for s in dev_seqs if s["subject"] != held_sub]
        ev = [s for s in dev_seqs if s["subject"] == held_sub]

        # 1a: Global PCA1
        X_tr_pos = np.concatenate([s["p2_pos"][s["v_start"] : s["v_end"]] for s in tr])
        mu_g, w_g = fit_pca1(X_tr_pos)
        cfg_pca = tune_pca1_params(tr, mu_g, w_g, causal_sma_fn, match_fn, args.smoke_test)

        # 1b: SpeedEnergy
        cfg_spd = tune_speed_params(tr, causal_sma_fn, match_fn, args.smoke_test)

        # 1c: Exercise-conditioned PCA1
        ex_models = {}
        tr_by_ex = defaultdict(list)
        for s in tr:
            tr_by_ex[s["exercise"]].append(s)
        for ex, er in tr_by_ex.items():
            xe = np.concatenate([s["p2_pos"][s["v_start"] : s["v_end"]] for s in er])
            if len(xe) >= 50:
                me, we = fit_pca1(xe)
                ce = tune_pca1_params(er, me, we, causal_sma_fn, match_fn, args.smoke_test)
                ex_models[ex] = (me, we, ce)

        for s in ev:
            q_act = s["p2_pos"][s["v_start"] : s["v_end"]]
            v_act = s["p2_vel"][s["v_start"] : s["v_end"]]
            _, ev_1a = run_causal_pca1_pipeline(
                q_act, mu_g, w_g, cfg_pca["pol"], cfg_pca["w_sma"], cfg_pca["w_b"],
                cfg_pca["th"], cfg_pca["tl"], cfg_pca["min_gap"], causal_sma_fn
            )
            preds_dev["Causal_PCA1_HystPeak"][s["key"]] = ev_1a

            _, ev_1b = run_causal_speed_pipeline(
                v_act, cfg_spd["w_sma"], cfg_spd["w_b"], cfg_spd["th"], cfg_spd["tl"], cfg_spd["min_gap"], causal_sma_fn
            )
            preds_dev["Causal_SpeedEnergy_HystPeak"][s["key"]] = ev_1b

            me, we, ce = ex_models.get(s["exercise"], (mu_g, w_g, cfg_pca))
            _, ev_1c = run_causal_pca1_pipeline(
                q_act, me, we, ce["pol"], ce["w_sma"], ce["w_b"], ce["th"], ce["tl"], ce["min_gap"], causal_sma_fn
            )
            preds_dev["Causal_PCA1_ExCond_HystPeak"][s["key"]] = ev_1c

    # Frozen Full-Dev -> Test54 for 1a, 1b, 1c
    X_dev_pos = np.concatenate([s["p2_pos"][s["v_start"] : s["v_end"]] for s in dev_seqs])
    mu_full, w_full = fit_pca1(X_dev_pos)
    cfg_pca_full = tune_pca1_params(dev_seqs, mu_full, w_full, causal_sma_fn, match_fn, args.smoke_test)
    cfg_spd_full = tune_speed_params(dev_seqs, causal_sma_fn, match_fn, args.smoke_test)

    ex_models_full = {}
    dev_by_ex = defaultdict(list)
    for s in dev_seqs:
        dev_by_ex[s["exercise"]].append(s)
    for ex, er in dev_by_ex.items():
        xe = np.concatenate([s["p2_pos"][s["v_start"] : s["v_end"]] for s in er])
        if len(xe) >= 50:
            me, we = fit_pca1(xe)
            ce = tune_pca1_params(er, me, we, causal_sma_fn, match_fn, args.smoke_test)
            ex_models_full[ex] = (me, we, ce)

    for s in test_seqs:
        q_act = s["p2_pos"][s["v_start"] : s["v_end"]]
        v_act = s["p2_vel"][s["v_start"] : s["v_end"]]
        _, preds_test["Causal_PCA1_HystPeak"][s["key"]] = run_causal_pca1_pipeline(
            q_act, mu_full, w_full, cfg_pca_full["pol"], cfg_pca_full["w_sma"], cfg_pca_full["w_b"],
            cfg_pca_full["th"], cfg_pca_full["tl"], cfg_pca_full["min_gap"], causal_sma_fn
        )
        _, preds_test["Causal_SpeedEnergy_HystPeak"][s["key"]] = run_causal_speed_pipeline(
            v_act, cfg_spd_full["w_sma"], cfg_spd_full["w_b"], cfg_spd_full["th"], cfg_spd_full["tl"], cfg_spd_full["min_gap"], causal_sma_fn
        )
        me, we, ce = ex_models_full.get(s["exercise"], (mu_full, w_full, cfg_pca_full))
        _, preds_test["Causal_PCA1_ExCond_HystPeak"][s["key"]] = run_causal_pca1_pipeline(
            q_act, me, we, ce["pol"], ce["w_sma"], ce["w_b"], ce["th"], ce["tl"], ce["min_gap"], causal_sma_fn
        )

    # ── 3. AIFit Offline Non-Causal Baseline (Cropped & Uncropped) ──
    print("\n[B] Running AIFit_Offline_Segmentation (is_causal=False)...", flush=True)
    ssm_dev_crop = precompute_aifit_ssm(dev_seqs, cropped=True)
    ssm_dev_full = precompute_aifit_ssm(dev_seqs, cropped=False)
    ssm_test_crop = precompute_aifit_ssm(test_seqs, cropped=True)
    ssm_test_full = precompute_aifit_ssm(test_seqs, cropped=False)

    for held_sub in dev_subs:
        tr = [s for s in dev_seqs if s["subject"] != held_sub]
        ev = [s for s in dev_seqs if s["subject"] == held_sub]
        cfg_c = tune_aifit_params(tr, ssm_dev_crop, True, match_fn, args.smoke_test)
        cfg_u = tune_aifit_params(tr, ssm_dev_full, False, match_fn, args.smoke_test)
        for s in ev:
            tc = estimate_aifit_period(ssm_dev_crop[s["key"]], alpha_period=cfg_c["alpha_period"])
            preds_dev["AIFit_Offline_Cropped"][s["key"]] = aifit_dp_segmentation(
                ssm_dev_crop[s["key"]], tc, warp=0.25, lam_tempo=cfg_c["lam_tempo"], reward_scale=cfg_c["reward_scale"], cropped=True
            )
            tu = estimate_aifit_period(ssm_dev_full[s["key"]], alpha_period=cfg_u["alpha_period"])
            preds_dev["AIFit_Offline_Uncropped"][s["key"]] = aifit_dp_segmentation(
                ssm_dev_full[s["key"]], tu, warp=0.25, lam_tempo=cfg_u["lam_tempo"], reward_scale=cfg_u["reward_scale"], cropped=False
            )

    cfg_c_full = tune_aifit_params(dev_seqs, ssm_dev_crop, True, match_fn, args.smoke_test)
    cfg_u_full = tune_aifit_params(dev_seqs, ssm_dev_full, False, match_fn, args.smoke_test)
    for s in test_seqs:
        tc = estimate_aifit_period(ssm_test_crop[s["key"]], alpha_period=cfg_c_full["alpha_period"])
        preds_test["AIFit_Offline_Cropped"][s["key"]] = aifit_dp_segmentation(
            ssm_test_crop[s["key"]], tc, warp=0.25, lam_tempo=cfg_c_full["lam_tempo"], reward_scale=cfg_c_full["reward_scale"], cropped=True
        )
        tu = estimate_aifit_period(ssm_test_full[s["key"]], alpha_period=cfg_u_full["alpha_period"])
        preds_test["AIFit_Offline_Uncropped"][s["key"]] = aifit_dp_segmentation(
            ssm_test_full[s["key"]], tu, warp=0.25, lam_tempo=cfg_u_full["lam_tempo"], reward_scale=cfg_u_full["reward_scale"], cropped=False
        )

    # ── 4. Evaluate & Save All Tables ──
    baseline_specs = [
        ("Causal_PCA1_HystPeak", True, False),
        ("Causal_SpeedEnergy_HystPeak", True, False),
        ("Causal_PCA1_ExCond_HystPeak", True, False),
        ("AIFit_Offline_Cropped", False, False),
        ("AIFit_Offline_Uncropped", False, True),
    ]

    summary_rows = []
    per_rec_rows = []
    per_ex_rows = []

    for cohort_name, crecs, pdict in [("Dev6", dev_seqs, preds_dev), ("Test54", test_seqs, preds_test)]:
        if not crecs:
            continue
        for bname, is_causal, use_full in baseline_specs:
            s_rows, r_rows = evaluate_cohort_full(crecs, pdict[bname], match_fn, tol_ms_list=TOLERANCES_MS, use_full_gt=use_full)
            for sr in s_rows:
                summary_rows.append({"cohort": cohort_name, "baseline": bname, "is_causal": is_causal, **sr})
            for rr in r_rows:
                per_rec_rows.append({"cohort": cohort_name, "baseline": bname, "is_causal": is_causal, **rr})

            # Per-exercise @ 300ms
            by_ex = defaultdict(list)
            for r in crecs:
                by_ex[r["exercise"]].append(r)
            for ex in sorted(by_ex.keys()):
                es, _ = evaluate_cohort_full(by_ex[ex], pdict[bname], match_fn, tol_ms_list=[300], use_full_gt=use_full)
                per_ex_rows.append({"cohort": cohort_name, "baseline": bname, "is_causal": is_causal, "exercise_id": ex, **es[0]})

    save_csv(os.path.join(out_dir, "b1_baselines_summary.csv"), summary_rows, root_dir)
    save_csv(os.path.join(out_dir, "b1_baselines_per_recording.csv"), per_rec_rows, root_dir)
    save_csv(os.path.join(out_dir, "b1_baselines_per_exercise.csv"), per_ex_rows, root_dir)
    save_manifest(
        out_dir,
        task_id="b1_baselines",
        repo_root=root_dir,
        cli_args=vars(args),
        extra={
            "elapsed_sec": time.time() - t0,
            "causality_checks": len(causality_rows),
            "causality_all_pass": all(r["passed"] == "PASS" for r in causality_rows),
        },
    )

    print("\n--- B1 SUMMARY @ 300ms ---")
    for r in summary_rows:
        if r["tolerance_ms"] == 300:
            print(
                f"  {r['cohort']:6s} | {r['baseline']:28s} | causal={str(r['is_causal']):5s} | "
                f"RecF1={r['recording_macro_f1']:.4f} | MicroF1={r['pooled_micro_f1']:.4f} | "
                f"CountMAE={r['count_mae']:.3f} | OBO={r['count_obo_pct']:.1f}%"
            )


if __name__ == "__main__":
    main()
