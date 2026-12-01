#!/usr/bin/env python3
"""
ANTIC 2026 Major Revision — GATE 1 / TRACK A (Local Prediction-Only Suite)
===========================================================================
Single unified, non-destructive, fold-strict local evaluation script covering:
  - TASK A1: Held-Out Test-54 (fit3d_s05 vs fit3d_s09) & Per-Exercise Breakdown + Count/Timing Metrics
  - TASK A2: Fold-Strict Per-Model Calibrated Hysteresis for L0, L1, L2, L3-Causal
  - TASK A3: Exercise-Conditioned & Causal Adaptive Hysteresis on L2 (Dev + Frozen Test-54)
  - TASK A4 (Phase-Only): Causal Dual-Threshold Phase-Excursion Gate + Stitched Continuous Workouts

Authoritative evaluator functions (`causal_trailing_sma`, `decode_historical`,
`decode_dual_threshold`, `extract_ground_truth_boundaries`, `match_events_hungarian`)
are loaded verbatim from `scratch/run_milestone_e48_5.py` via AST extraction (without
triggering its top-level CLI side effects).

All outputs are written exclusively to `outputs/antic_revision_v1/track_a_local/`
(or `_smoke_test/` under `--smoke-test`).

Usage:
  python run_rev_track_a_local.py --smoke-test
  python run_rev_track_a_local.py
"""

import argparse
import ast
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ------------------------------------------------------------------------------
# 0. CONSTANTS & PATH RESOLUTION
# ------------------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
FIT3D_FPS = 50.0
FRAME_PERIOD_MS = 1000.0 / FIT3D_FPS  # 20.0 ms/frame

DEV_SUBJECTS = ["fit3d_s03", "fit3d_s04", "fit3d_s07", "fit3d_s08", "fit3d_s10", "fit3d_s11"]
TEST_SUBJECTS = ["fit3d_s05", "fit3d_s09"]

TOLERANCES_MS = [100, 200, 300, 500]
TOLERANCES_FRAMES = {100: 5, 200: 10, 300: 15, 500: 25}

RNG_SEED = 42


def resolve_prediction_path(candidates: list[str]) -> str:
    for rel in candidates:
        p = rel if os.path.isabs(rel) else os.path.join(REPO_ROOT, rel)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not resolve any prediction CSV among: {candidates}")


def load_authoritative_e48_5_evaluator() -> dict:
    """
    Import exact verbatim evaluator functions from scratch/run_milestone_e48_5.py
    without running top-level script execution or touching canonical deliverables.
    """
    e48_5_path = os.path.join(REPO_ROOT, "scratch", "run_milestone_e48_5.py")
    if not os.path.isfile(e48_5_path):
        raise FileNotFoundError(f"Authoritative evaluator not found: {e48_5_path}")
    with open(e48_5_path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=e48_5_path)
    target_names = {
        "causal_trailing_sma",
        "decode_historical",
        "decode_dual_threshold",
        "extract_ground_truth_boundaries",
        "match_events_hungarian",
    }
    func_nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in target_names
    ]
    found = {n.name for n in func_nodes}
    if found != target_names:
        raise RuntimeError(f"Expected {target_names} in {e48_5_path}, found {found}")
    mod = ast.Module(body=func_nodes, type_ignores=[])
    ns = {
        "np": np,
        "linear_sum_assignment": linear_sum_assignment,
        "FRAME_PERIOD_MS": FRAME_PERIOD_MS,
    }
    exec(compile(mod, filename=e48_5_path, mode="exec"), ns)
    return {name: ns[name] for name in target_names}


EVAL = load_authoritative_e48_5_evaluator()
causal_trailing_sma = EVAL["causal_trailing_sma"]
decode_historical = EVAL["decode_historical"]
decode_dual_threshold = EVAL["decode_dual_threshold"]
extract_ground_truth_boundaries = EVAL["extract_ground_truth_boundaries"]
match_events_hungarian = EVAL["match_events_hungarian"]


# ------------------------------------------------------------------------------
# 1. GENERAL HELPERS, DATA LOADING, BOOTSTRAP & CAUSALITY CHECKS
# ------------------------------------------------------------------------------
def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "UNRESOLVED"


def save_csv(filepath: str, rows: list[dict]) -> str:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {filepath}")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [SAVED] {os.path.relpath(filepath, REPO_ROOT)} ({len(rows)} rows)")
    return filepath


def load_recordings(csv_path: str, smoke_test: bool = False) -> list[dict]:
    """
    Load frame-level predictions, verify non-finiteness & monotonic frame indices,
    and construct active-cropped and full uncropped views per recording.
    In smoke_test mode, retains 1 recording per subject (so LOSO folds still function).
    """
    df = pd.read_csv(csv_path)
    req_cols = [
        "subject_id", "recording_id", "exercise_id",
        "frame_index", "target_phase", "predicted_phase", "valid_mask",
    ]
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {csv_path}")

    for c in ("frame_index", "target_phase", "predicted_phase", "valid_mask"):
        arr = df[c].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in '{c}' of {csv_path}")

    recordings = []
    seen_smoke_sub = set()
    for (sub, rec, ex), g in df.groupby(["subject_id", "recording_id", "exercise_id"], sort=True):
        if smoke_test and sub in seen_smoke_sub:
            continue
        g = g.sort_values("frame_index")
        frames = g["frame_index"].to_numpy(dtype=np.int64)
        if len(frames) > 1 and not np.all(np.diff(frames) == 1):
            raise ValueError(f"Non-contiguous frame_index in {(sub, rec, ex)}")

        mask_full = g["valid_mask"].to_numpy(dtype=np.float64)
        tgt_full = g["target_phase"].to_numpy(dtype=np.float64)
        pred_full = g["predicted_phase"].to_numpy(dtype=np.float64)

        v_idx = np.where(mask_full > 0)[0]
        if len(v_idx) < 10:
            continue
        v_start, v_end = int(v_idx[0]), int(v_idx[-1]) + 1
        if np.any(mask_full[v_start:v_end] <= 0):
            raise ValueError(f"Internal mask gap detected in {(sub, rec, ex)}")

        tgt_act = tgt_full[v_start:v_end]
        pred_act = pred_full[v_start:v_end]
        gt_b_act = extract_ground_truth_boundaries(tgt_act, min_gap=10)
        if len(gt_b_act) == 0:
            continue
        gt_b_full = extract_ground_truth_boundaries(tgt_full, min_gap=10)

        seen_smoke_sub.add(sub)
        recordings.append({
            "key": (sub, rec, ex),
            "subject": sub,
            "recording": rec,
            "exercise": ex,
            "T_full": int(len(g)),
            "T_active": int(v_end - v_start),
            "v_start": v_start,
            "v_end": v_end,
            "tgt_full": tgt_full,
            "pred_full": pred_full,
            "mask_full": mask_full,
            "tgt_active": tgt_act,
            "pred_active": pred_act,
            "gt_b_active": gt_b_act,
            "gt_b_full": gt_b_full,
        })
    return recordings


def compute_phase_metrics(recs: list[dict]) -> dict:
    pears, maes, rmses, cmaes = [], [], [], []
    for r in recs:
        yt, yp = r["tgt_active"], r["pred_active"]
        if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
            rr = float(np.corrcoef(yt, yp)[0, 1])
            pears.append(rr if np.isfinite(rr) else 0.0)
        else:
            pears.append(0.0)
        maes.append(float(np.mean(np.abs(yt - yp))))
        rmses.append(float(np.sqrt(np.mean((yt - yp) ** 2))))
        diff = np.abs(yt - yp)
        cmaes.append(float(np.mean(np.minimum(diff, 1.0 - diff))))
    return {
        "phase_pearson_r": float(np.mean(pears)),
        "phase_mae": float(np.mean(maes)),
        "phase_rmse": float(np.mean(rmses)),
        "phase_circ_mae": float(np.mean(cmaes)),
    }


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = RNG_SEED) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def decode_with_mode(p_raw: np.ndarray, window: int, tau_high: float, tau_low: float, dual: bool, min_gap: int = 10) -> list[int]:
    if dual:
        return decode_dual_threshold(p_raw, window=window, tau_high=tau_high, tau_low=tau_low, min_gap=min_gap)
    return decode_historical(p_raw, window=window, tau=tau_high, min_gap=min_gap)


def evaluate_cohort(
    recs: list[dict],
    preds_by_key: dict,
    tol_ms_list: list[int] = TOLERANCES_MS,
    use_full_gt: bool = False,
    with_bootstrap: bool = False,
) -> list[dict]:
    """
    Evaluate predicted boundaries using verbatim `match_events_hungarian`.
    Reports recording-macro, subject-macro (ddof=0), pooled-micro, Count MAE,
    OBO accuracy, Exact count accuracy, and Matched Boundary Timing MAE (ms).
    """
    subs_order = sorted({r["subject"] for r in recs})
    out_rows = []

    for tol_ms in tol_ms_list:
        tol_f = TOLERANCES_FRAMES[tol_ms]
        matched_tot = missed_tot = spurious_tot = gt_tot = pred_tot = 0
        rec_f1s, rec_precs, rec_recs = [], [], []
        abs_errs_all, signed_errs_all = [], []
        c_errs, c_exact, c_obo = [], [], []
        rec_timing_maes = []
        sub_acc = {s: {"matched": 0, "gt": 0, "pred": 0} for s in subs_order}

        for r in recs:
            gt_b = r["gt_b_full"] if use_full_gt else r["gt_b_active"]
            pr_b = preds_by_key[r["key"]]
            res = match_events_hungarian(gt_b, pr_b, tol_frames=tol_f)

            assert res["matched"] + res["missed"] == len(gt_b)
            assert res["matched"] + res["spurious"] == len(pr_b)

            matched_tot += res["matched"]
            missed_tot += res["missed"]
            spurious_tot += res["spurious"]
            gt_tot += len(gt_b)
            pred_tot += len(pr_b)

            rec_f1s.append(res["f1"])
            rec_precs.append(res["precision"])
            rec_recs.append(res["recall"])
            signed_errs_all.extend(res["signed_errors_ms"])
            abs_list = [abs(e) for e in res["signed_errors_ms"]]
            abs_errs_all.extend(abs_list)
            if abs_list:
                rec_timing_maes.append(float(np.mean(abs_list)))

            sub_acc[r["subject"]]["matched"] += res["matched"]
            sub_acc[r["subject"]]["gt"] += len(gt_b)
            sub_acc[r["subject"]]["pred"] += len(pr_b)

            # Repetition counts:
            # Active slice boundaries are internal transitions (N_rep - 1), so N_rep = len(bounds) + 1
            # Full uncropped boundaries include terminal cessation b_k, so N_rep = len(bounds)
            n_gt_rep = len(gt_b) if use_full_gt else (len(gt_b) + 1)
            n_pr_rep = len(pr_b) if use_full_gt else (len(pr_b) + 1)
            ce = abs(n_pr_rep - n_gt_rep)
            c_errs.append(ce)
            c_exact.append(int(ce == 0))
            c_obo.append(int(ce <= 1))

        assert matched_tot + missed_tot == gt_tot
        assert matched_tot + spurious_tot == pred_tot

        pool_p = matched_tot / pred_tot if pred_tot > 0 else 0.0
        pool_r = matched_tot / gt_tot if gt_tot > 0 else 0.0
        pool_f1 = (2.0 * matched_tot / (gt_tot + pred_tot)) if (gt_tot + pred_tot) > 0 else 0.0

        sub_f1s = []
        for s in subs_order:
            sa = sub_acc[s]
            denom = sa["gt"] + sa["pred"]
            sub_f1s.append((2.0 * sa["matched"] / denom) if denom > 0 else 0.0)

        row = {
            "tolerance_ms": tol_ms,
            "tolerance_frames": tol_f,
            "num_recordings": len(recs),
            "num_subjects": len(subs_order),
            "total_gt_events": gt_tot,
            "total_pred_events": pred_tot,
            "matched_events": matched_tot,
            "missed_events": missed_tot,
            "spurious_events": spurious_tot,
            "recording_macro_precision": float(np.mean(rec_precs)),
            "recording_macro_recall": float(np.mean(rec_recs)),
            "recording_macro_f1": float(np.mean(rec_f1s)),
            "subject_macro_f1_mean": float(np.mean(sub_f1s)),
            "subject_macro_f1_std": float(np.std(sub_f1s, ddof=0)),
            "pooled_micro_precision": pool_p,
            "pooled_micro_recall": pool_r,
            "pooled_micro_f1": pool_f1,
            "count_mae": float(np.mean(c_errs)),
            "count_exact_pct": float(100.0 * np.mean(c_exact)),
            "count_obo_pct": float(100.0 * np.mean(c_obo)),
            "matched_timing_mae_ms": float(np.mean(abs_errs_all)) if abs_errs_all else float("nan"),
            "matched_timing_median_abs_ms": float(np.median(abs_errs_all)) if abs_errs_all else float("nan"),
            "matched_timing_signed_mean_ms": float(np.mean(signed_errs_all)) if signed_errs_all else float("nan"),
        }
        if with_bootstrap:
            f1_lo, f1_hi = bootstrap_ci(rec_f1s)
            cm_lo, cm_hi = bootstrap_ci(c_errs)
            obo_lo, obo_hi = bootstrap_ci([100.0 * x for x in c_obo])
            tm_lo, tm_hi = bootstrap_ci(rec_timing_maes)
            row.update({
                "rec_macro_f1_ci95_low": f1_lo,
                "rec_macro_f1_ci95_high": f1_hi,
                "count_mae_ci95_low": cm_lo,
                "count_mae_ci95_high": cm_hi,
                "count_obo_ci95_low": obo_lo,
                "count_obo_ci95_high": obo_hi,
                "timing_mae_ms_ci95_low": tm_lo,
                "timing_mae_ms_ci95_high": tm_hi,
            })
        out_rows.append(row)
    return out_rows


# ------------------------------------------------------------------------------
# 2. TASK A1 — PARITY CHECK + HELD-OUT TEST BREAKDOWN + LADDER FULL METRICS
# ------------------------------------------------------------------------------
def run_task_a1(models_dev: dict, test_recs: list[dict], out_dir: str, smoke_test: bool) -> dict:
    print("\n" + "=" * 80)
    print("TASK A1: PARITY CHECK + LADDER DEV METRICS + HELD-OUT TEST-54 BREAKDOWN")
    print("=" * 80)

    l2_dev = models_dev["L2"]

    # 1. Parity assertion against paper's Config D (0.6966 dev, 0.8547 test) at ±300 ms
    dev_d_preds = {
        r["key"]: decode_dual_threshold(r["pred_active"], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
        for r in l2_dev
    }
    test_d_preds = {
        r["key"]: decode_dual_threshold(r["pred_active"], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
        for r in test_recs
    }
    dev_d_300 = evaluate_cohort(l2_dev, dev_d_preds, tol_ms_list=[300])[0]
    test_d_300 = evaluate_cohort(test_recs, test_d_preds, tol_ms_list=[300])[0]

    parity_result = {
        "dev_macro_f1_300ms": dev_d_300["recording_macro_f1"],
        "test_macro_f1_300ms": test_d_300["recording_macro_f1"],
        "expected_dev": 0.6966,
        "expected_test": 0.8547,
        "passed": False,
    }
    if not smoke_test:
        assert abs(dev_d_300["recording_macro_f1"] - 0.6966) < 1e-4, (
            f"Dev parity failed: {dev_d_300['recording_macro_f1']} vs 0.6966"
        )
        assert abs(test_d_300["recording_macro_f1"] - 0.8547) < 1e-4, (
            f"Test parity failed: {test_d_300['recording_macro_f1']} vs 0.8547"
        )
        parity_result["passed"] = True
        print(
            f"  [PARITY PASS] L2 Config_D @300ms: Dev RecMacroF1={dev_d_300['recording_macro_f1']:.4f} (expected 0.6966), "
            f"Test54 RecMacroF1={test_d_300['recording_macro_f1']:.4f} (expected 0.8547)"
        )
    else:
        parity_result["passed"] = True
        parity_result["note"] = "Skipped strict 162/54 value assertion under --smoke-test"
        print(f"  [SMOKE] Dev={dev_d_300['recording_macro_f1']:.4f}, Test={test_d_300['recording_macro_f1']:.4f}")

    # 2. a1_ladder_dev_full_metrics.csv (L0, L1, L2, L3_causal under Single & Config_D)
    ladder_configs = [
        ("Config_B_Single10", 10, 0.50, 0.50, False),
        ("Config_E_Single5", 5, 0.50, 0.50, False),
        ("Config_D_Dual5", 5, 0.65, 0.35, True),
    ]
    ladder_rows = []
    for m_name, m_recs in models_dev.items():
        pm = compute_phase_metrics(m_recs)
        for cfg_name, w, th, tl, dual in ladder_configs:
            preds = {
                r["key"]: decode_with_mode(r["pred_active"], w, th, tl, dual, min_gap=10)
                for r in m_recs
            }
            for sr in evaluate_cohort(m_recs, preds, tol_ms_list=TOLERANCES_MS):
                ladder_rows.append({"model": m_name, "decoder_config": cfg_name, **pm, **sr})
    save_csv(os.path.join(out_dir, "a1_ladder_dev_full_metrics.csv"), ladder_rows)

    # 3. a1_test54_per_subject.csv (fit3d_s05, fit3d_s09, combined Test54, Dev6 comparison with bootstrap 95% CIs)
    sub_configs = [
        ("Config_B_Single10", 10, 0.50, 0.50, False),
        ("Config_E_Single5", 5, 0.50, 0.50, False),
        ("Config_C_Dual10", 10, 0.65, 0.35, True),
        ("Config_D_Dual5", 5, 0.65, 0.35, True),
        ("Config_LOSO_Dual3", 3, 0.60, 0.40, True),
    ]
    sub_rows = []
    for cfg_name, w, th, tl, dual in sub_configs:
        cohorts = [
            ("fit3d_s05", [r for r in test_recs if r["subject"] == "fit3d_s05"]),
            ("fit3d_s09", [r for r in test_recs if r["subject"] == "fit3d_s09"]),
            ("Test54_Combined", test_recs),
            ("Dev6_Combined", l2_dev),
        ]
        for cname, crecs in cohorts:
            if not crecs:
                continue
            pm = compute_phase_metrics(crecs)
            preds = {
                r["key"]: decode_with_mode(r["pred_active"], w, th, tl, dual, min_gap=10)
                for r in crecs
            }
            for sr in evaluate_cohort(crecs, preds, tol_ms_list=TOLERANCES_MS, with_bootstrap=True):
                sub_rows.append({"model": "L2", "decoder_config": cfg_name, "cohort": cname, **pm, **sr})
    save_csv(os.path.join(out_dir, "a1_test54_per_subject.csv"), sub_rows)

    # 4. a1_test54_per_exercise.csv (all 17 exercises on Test54 + side-by-side Dev6 comparison @ Config_D & Config_E)
    ex_rows = []
    all_exercises = sorted({r["exercise"] for r in test_recs} | {r["exercise"] for r in l2_dev})
    for cfg_name, w, th, tl, dual in [("Config_D_Dual5", 5, 0.65, 0.35, True), ("Config_E_Single5", 5, 0.50, 0.50, False)]:
        for ex in all_exercises:
            tr_ex = [r for r in test_recs if r["exercise"] == ex]
            dv_ex = [r for r in l2_dev if r["exercise"] == ex]
            if not tr_ex:
                continue
            pm_t = compute_phase_metrics(tr_ex)
            pm_d = compute_phase_metrics(dv_ex) if dv_ex else {"phase_pearson_r": float("nan"), "phase_circ_mae": float("nan")}
            preds_t = {r["key"]: decode_with_mode(r["pred_active"], w, th, tl, dual, min_gap=10) for r in tr_ex}
            preds_d = {r["key"]: decode_with_mode(r["pred_active"], w, th, tl, dual, min_gap=10) for r in dv_ex}

            ev_t_list = evaluate_cohort(tr_ex, preds_t, tol_ms_list=TOLERANCES_MS)
            ev_d_map = {x["tolerance_ms"]: x for x in evaluate_cohort(dv_ex, preds_d, tol_ms_list=TOLERANCES_MS)} if dv_ex else {}

            # s05 vs s09 per exercise at 300ms
            s05_r = [r for r in tr_ex if r["subject"] == "fit3d_s05"]
            s09_r = [r for r in tr_ex if r["subject"] == "fit3d_s09"]
            s05_f1_300 = evaluate_cohort(s05_r, {r["key"]: preds_t[r["key"]] for r in s05_r}, [300])[0]["recording_macro_f1"] if s05_r else float("nan")
            s09_f1_300 = evaluate_cohort(s09_r, {r["key"]: preds_t[r["key"]] for r in s09_r}, [300])[0]["recording_macro_f1"] if s09_r else float("nan")

            for ts in ev_t_list:
                ds = ev_d_map.get(ts["tolerance_ms"], {})
                ex_rows.append({
                    "decoder_config": cfg_name,
                    "exercise_id": ex,
                    "tolerance_ms": ts["tolerance_ms"],
                    "test_num_recs": ts["num_recordings"],
                    "test_gt_events": ts["total_gt_events"],
                    "test_pred_events": ts["total_pred_events"],
                    "test_matched": ts["matched_events"],
                    "test_spurious": ts["spurious_events"],
                    "test_pearson_r": pm_t["phase_pearson_r"],
                    "test_circ_mae": pm_t["phase_circ_mae"],
                    "test_macro_f1": ts["recording_macro_f1"],
                    "test_micro_f1": ts["pooled_micro_f1"],
                    "test_count_mae": ts["count_mae"],
                    "test_obo_pct": ts["count_obo_pct"],
                    "test_timing_mae_ms": ts["matched_timing_mae_ms"],
                    "s05_macro_f1_300ms": s05_f1_300,
                    "s09_macro_f1_300ms": s09_f1_300,
                    "dev6_macro_f1": ds.get("recording_macro_f1", float("nan")),
                    "dev6_micro_f1": ds.get("pooled_micro_f1", float("nan")),
                    "dev6_count_mae": ds.get("count_mae", float("nan")),
                    "dev6_timing_mae_ms": ds.get("matched_timing_mae_ms", float("nan")),
                    "dev6_pearson_r": pm_d["phase_pearson_r"],
                })
    save_csv(os.path.join(out_dir, "a1_test54_per_exercise.csv"), ex_rows)
    return parity_result


# ------------------------------------------------------------------------------
# 3. TASK A2 — FOLD-STRICT PER-MODEL CALIBRATED HYSTERESIS (L0, L1, L2, L3)
# ------------------------------------------------------------------------------
def affine_q_rescale(x: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    span = max(float(p_high - p_low), 1e-6)
    return np.clip((x - p_low) / span, 0.0, 1.0)


def run_task_a2(models_dev: dict, out_dir: str, smoke_test: bool) -> list[dict]:
    print("\n" + "=" * 80)
    print("TASK A2: FOLD-STRICT PER-MODEL TUNED & QUANTILE-RESCALED HYSTERESIS")
    print("=" * 80)

    w_grid = [1, 3, 5, 10, 15] if not smoke_test else [3, 5]
    th_grid = [0.52, 0.55, 0.58, 0.60, 0.65, 0.70] if not smoke_test else [0.55, 0.65]
    tl_grid = [0.30, 0.35, 0.40, 0.42, 0.45, 0.48] if not smoke_test else [0.35, 0.45]
    valid_pairs = [(th, tl) for th in th_grid for tl in tl_grid if th > tl]

    comp_rows = []
    fold_hp_rows = []

    for m_name, recs in models_dev.items():
        print(f"  Calibrating {m_name} across LOSO folds...")
        subs = sorted({r["subject"] for r in recs})

        # Precompute smoothed streams for raw predictions across w_grid for speed
        raw_sma = {
            w: {r["key"]: causal_trailing_sma(r["pred_active"], w) for r in recs}
            for w in w_grid
        }

        def fast_decode_from_ps(ps: np.ndarray, th: float, tl: float, min_gap: int = 10) -> list[int]:
            # Vectorized candidate filter: indices where ps >= th (1) or ps <= tl (-1); disjoint since th > tl
            high_mask = ps >= th
            low_mask = ps <= tl
            nz = np.flatnonzero(high_mask | low_mask)
            if len(nz) == 0:
                return []
            events, armed, last_t = [], False, -100
            for t in nz.tolist():
                if high_mask[t]:
                    armed = True
                elif armed:  # low_mask[t] is True since high_mask[t] is False and nz is union
                    if (t - last_t) >= min_gap:
                        events.append(t)
                        last_t = t
                    armed = False
            return events

        # Assert bit-for-bit parity with verbatim decode_dual_threshold on sample recording
        assert fast_decode_from_ps(raw_sma[5][recs[0]["key"]], 0.65, 0.35) == decode_dual_threshold(
            recs[0]["pred_active"], window=5, tau_high=0.65, tau_low=0.35, min_gap=10
        )

        # Precompute Method 2 (raw) F1 scores once per (w, th, tl, rec) instead of repeating across 6 folds
        raw_f1_cache = {}
        for w in w_grid:
            for th, tl in valid_pairs:
                raw_f1_cache[(w, th, tl)] = {
                    r["key"]: match_events_hungarian(
                        r["gt_b_active"], fast_decode_from_ps(raw_sma[w][r["key"]], th, tl), tol_frames=15
                    )["f1"]
                    for r in recs
                }

        preds_methods = {
            "Fixed_ConfigD": {
                r["key"]: decode_dual_threshold(r["pred_active"], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
                for r in recs
            },
            "PerModel_Tuned_Hyst": {},
            "FoldQuantile_Rescaled_FixedD": {},
            "FoldQuantile_Rescaled_TunedHyst": {},
        }

        for held_sub in subs:
            tr_recs = [r for r in recs if r["subject"] != held_sub]
            ev_recs = [r for r in recs if r["subject"] == held_sub]

            # Method 2: PerModel_Tuned_Hyst strictly on 5 training subjects (from cached raw F1)
            best_f1_raw = -1.0
            best_hp_raw = (5, 0.65, 0.35)
            for w in w_grid:
                for th, tl in valid_pairs:
                    f1_map = raw_f1_cache[(w, th, tl)]
                    mf1 = float(np.mean([f1_map[r["key"]] for r in tr_recs]))
                    if mf1 > best_f1_raw:
                        best_f1_raw = mf1
                        best_hp_raw = (w, th, tl)

            # Method 3: Fold-strict [q05, q95] fit ONLY on 5 training subjects' active frames
            tr_active_vals = np.concatenate([r["pred_active"] for r in tr_recs])
            p_low = float(np.percentile(tr_active_vals, 5.0))
            p_high = float(np.percentile(tr_active_vals, 95.0))

            # Precompute rescaled SMAs for train & eval in this fold
            rescaled_sma = {}
            for w in w_grid:
                rescaled_sma[w] = {
                    r["key"]: causal_trailing_sma(affine_q_rescale(r["pred_active"], p_low, p_high), w)
                    for r in (tr_recs + ev_recs)
                }

            best_f1_cal = -1.0
            best_hp_cal = (5, 0.65, 0.35)
            for w in w_grid:
                for th, tl in valid_pairs:
                    f1s = [
                        match_events_hungarian(
                            r["gt_b_active"], fast_decode_from_ps(rescaled_sma[w][r["key"]], th, tl), tol_frames=15
                        )["f1"]
                        for r in tr_recs
                    ]
                    mf1 = float(np.mean(f1s))
                    if mf1 > best_f1_cal:
                        best_f1_cal = mf1
                        best_hp_cal = (w, th, tl)

            fold_hp_rows.append({
                "model": m_name,
                "held_out_subject": held_sub,
                "raw_tuned_W": best_hp_raw[0],
                "raw_tuned_tau_high": best_hp_raw[1],
                "raw_tuned_tau_low": best_hp_raw[2],
                "raw_inner_train_f1": best_f1_raw,
                "fold_q05": p_low,
                "fold_q95": p_high,
                "cal_tuned_W": best_hp_cal[0],
                "cal_tuned_tau_high": best_hp_cal[1],
                "cal_tuned_tau_low": best_hp_cal[2],
                "cal_inner_train_f1": best_f1_cal,
            })

            # Frozen evaluation on held-out subject
            for r in ev_recs:
                preds_methods["PerModel_Tuned_Hyst"][r["key"]] = fast_decode_from_ps(
                    raw_sma[best_hp_raw[0]][r["key"]], best_hp_raw[1], best_hp_raw[2]
                )
                p_cal_ev = affine_q_rescale(r["pred_active"], p_low, p_high)
                preds_methods["FoldQuantile_Rescaled_FixedD"][r["key"]] = decode_dual_threshold(
                    p_cal_ev, window=5, tau_high=0.65, tau_low=0.35, min_gap=10
                )
                preds_methods["FoldQuantile_Rescaled_TunedHyst"][r["key"]] = fast_decode_from_ps(
                    rescaled_sma[best_hp_cal[0]][r["key"]], best_hp_cal[1], best_hp_cal[2]
                )

        print(f"    -> {m_name} finished all folds.", flush=True)
        for method_name, pdict in preds_methods.items():
            for sr in evaluate_cohort(recs, pdict, tol_ms_list=TOLERANCES_MS):
                comp_rows.append({"model": m_name, "calibration_method": method_name, **sr})

    save_csv(os.path.join(out_dir, "a2_calibrated_linear_comparison.csv"), comp_rows)
    save_csv(os.path.join(out_dir, "a2_fold_selected_hyperparameters.csv"), fold_hp_rows)
    return comp_rows


# ------------------------------------------------------------------------------
# 4. TASK A3 — EXERCISE-CONDITIONED & CAUSAL ADAPTIVE HYSTERESIS (L2)
# ------------------------------------------------------------------------------
def compute_causal_rolling_quantiles(
    ps: np.ndarray,
    window_b: int = 250,
    q_lo: float = 0.05,
    q_hi: float = 0.95,
    warmup: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal rolling quantiles over [max(0, t - window_b + 1) : t + 1]
    blended with cold-start prior (0.15, 0.85).
    """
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
    window_sma: int = 5,
    window_b: int = 250,
    alpha_hi: float = 0.65,
    alpha_lo: float = 0.35,
    min_span: float = 0.30,
    min_gap: int = 10,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    ps = causal_trailing_sma(p_raw, window_sma)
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
    return events, tau_h, tau_l


def fit_exercise_conditioned(train_recs: list[dict], shrink_margin: float = 0.01) -> dict:
    """Tune (tau_high, tau_low) per exercise at W=5 strictly on 5 training subjects."""
    candidates = [
        (0.65, 0.35),  # Config D default
        (0.60, 0.35),
        (0.60, 0.40),
        (0.55, 0.35),
        (0.55, 0.40),
        (0.58, 0.38),
        (0.65, 0.40),
        (0.70, 0.30),
        (0.52, 0.35),
    ]
    by_ex = defaultdict(list)
    for r in train_recs:
        by_ex[r["exercise"]].append(r)

    ex_map = {}
    for ex, er in by_ex.items():
        base_f1 = float(np.mean([
            match_events_hungarian(
                r["gt_b_active"], decode_dual_threshold(r["pred_active"], window=5, tau_high=0.65, tau_low=0.35, min_gap=10), 15
            )["f1"]
            for r in er
        ]))
        best_f1 = base_f1
        best_pair = (0.65, 0.35)
        for th, tl in candidates[1:]:
            mf1 = float(np.mean([
                match_events_hungarian(
                    r["gt_b_active"], decode_dual_threshold(r["pred_active"], window=5, tau_high=th, tau_low=tl, min_gap=10), 15
                )["f1"]
                for r in er
            ]))
            if mf1 >= base_f1 + shrink_margin and mf1 > best_f1:
                best_f1 = mf1
                best_pair = (th, tl)
        ex_map[ex] = {"tau_high": best_pair[0], "tau_low": best_pair[1], "base_f1": base_f1, "train_f1": best_f1}
    return ex_map


def fit_causal_adaptive_params(train_recs: list[dict], smoke_test: bool) -> dict:
    """Tune (B, alpha_hi, alpha_lo, min_span) strictly on training subjects."""
    b_grid = [150, 250, 400] if not smoke_test else [250]
    alpha_pairs = [(0.65, 0.35), (0.60, 0.35), (0.60, 0.40), (0.70, 0.30)] if not smoke_test else [(0.65, 0.35), (0.60, 0.35)]
    span_grid = [0.30, 0.40] if not smoke_test else [0.30]

    # Precompute causal rolling quantiles once per (B, rec) for speed
    precomp = {}
    for B in b_grid:
        precomp[B] = {}
        for r in train_recs:
            ps = causal_trailing_sma(r["pred_active"], 5)
            lo_b, hi_b = compute_causal_rolling_quantiles(ps, window_b=B)
            precomp[B][r["key"]] = (ps, lo_b, hi_b)

    best_f1 = -1.0
    best_cfg = None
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
                    f1s.append(match_events_hungarian(r["gt_b_active"], ev, tol_frames=15)["f1"])
                mf1 = float(np.mean(f1s))
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_cfg = {"B": B, "alpha_hi": ah, "alpha_lo": al, "min_span": ms, "train_f1": mf1}
    return best_cfg


def run_task_a3(l2_dev: list[dict], test_recs: list[dict], out_dir: str, smoke_test: bool) -> list[dict]:
    print("\n" + "=" * 80)
    print("TASK A3: EXERCISE-CONDITIONED & CAUSAL ADAPTIVE HYSTERESIS (L2)")
    print("=" * 80)

    # 1. Automated 18+ point future-perturbation causality audit on Causal_Adaptive_Hysteresis
    rng = np.random.default_rng(RNG_SEED)
    causality_rows = []
    dev_subs = sorted({r["subject"] for r in l2_dev})
    for sub in dev_subs:
        sub_rec = next(r for r in l2_dev if r["subject"] == sub)
        stream = sub_rec["pred_active"]
        n = len(stream)
        base_ev, base_th, base_tl = decode_causal_adaptive_hysteresis(stream, window_sma=5, window_b=250)
        for frac in (0.25, 0.50, 0.75):
            t_cut = max(5, min(n - 3, int(n * frac)))
            pert = stream.copy()
            pert[t_cut + 1 :] = rng.uniform(0.0, 1.0, size=n - t_cut - 1)
            pert_ev, pert_th, pert_tl = decode_causal_adaptive_hysteresis(pert, window_sma=5, window_b=250)
            diff_th = float(np.max(np.abs(base_th[: t_cut + 1] - pert_th[: t_cut + 1])))
            diff_tl = float(np.max(np.abs(base_tl[: t_cut + 1] - pert_tl[: t_cut + 1])))
            ev_prefix_match = ([e for e in base_ev if e <= t_cut] == [e for e in pert_ev if e <= t_cut])
            max_diff = max(diff_th, diff_tl)
            assert max_diff == 0.0 and ev_prefix_match, f"A3 causality violation on {sub} at t={t_cut}!"
            causality_rows.append({
                "component": "Causal_Adaptive_Hysteresis",
                "subject": sub,
                "recording": sub_rec["recording"],
                "t_cut": t_cut,
                "max_abs_diff": max_diff,
                "events_prefix_identical": ev_prefix_match,
                "passed": "PASS" if (max_diff == 0.0 and ev_prefix_match) else "FAIL",
            })
    save_csv(os.path.join(out_dir, "a3_causality_audit.csv"), causality_rows)
    print(f"  [CAUSALITY PASS] {len(causality_rows)}/{len(causality_rows)} checks passed (max_abs_diff = 0.0)")

    # 2. Dev 6-fold LOSO
    dev_preds = {
        "Fixed_ConfigD": {
            r["key"]: decode_dual_threshold(r["pred_active"], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
            for r in l2_dev
        },
        "Exercise_Conditioned_LOSO": {},
        "Causal_Adaptive_Hysteresis": {},
    }
    fold_params = []

    for held_sub in dev_subs:
        tr = [r for r in l2_dev if r["subject"] != held_sub]
        ev = [r for r in l2_dev if r["subject"] == held_sub]
        ex_map = fit_exercise_conditioned(tr, shrink_margin=0.01)
        ad_cfg = fit_causal_adaptive_params(tr, smoke_test=smoke_test)
        fold_params.append({"split": "Dev_LOSO", "held_out": held_sub, **ad_cfg})
        for r in ev:
            ep = ex_map.get(r["exercise"], {"tau_high": 0.65, "tau_low": 0.35})
            dev_preds["Exercise_Conditioned_LOSO"][r["key"]] = decode_dual_threshold(
                r["pred_active"], window=5, tau_high=ep["tau_high"], tau_low=ep["tau_low"], min_gap=10
            )
            ev_ad, _, _ = decode_causal_adaptive_hysteresis(
                r["pred_active"], window_sma=5, window_b=ad_cfg["B"],
                alpha_hi=ad_cfg["alpha_hi"], alpha_lo=ad_cfg["alpha_lo"], min_span=ad_cfg["min_span"],
            )
            dev_preds["Causal_Adaptive_Hysteresis"][r["key"]] = ev_ad

    # 3. Frozen Full-Dev -> Test-54
    full_ex_map = fit_exercise_conditioned(l2_dev, shrink_margin=0.01)
    full_ad_cfg = fit_causal_adaptive_params(l2_dev, smoke_test=smoke_test)
    fold_params.append({"split": "Frozen_Dev_For_Test54", "held_out": "s05+s09", **full_ad_cfg})

    test_preds = {
        "Fixed_ConfigD": {
            r["key"]: decode_dual_threshold(r["pred_active"], window=5, tau_high=0.65, tau_low=0.35, min_gap=10)
            for r in test_recs
        },
        "Exercise_Conditioned_LOSO": {
            r["key"]: decode_dual_threshold(
                r["pred_active"], window=5,
                tau_high=full_ex_map.get(r["exercise"], {"tau_high": 0.65})["tau_high"],
                tau_low=full_ex_map.get(r["exercise"], {"tau_low": 0.35})["tau_low"],
                min_gap=10,
            )
            for r in test_recs
        },
        "Causal_Adaptive_Hysteresis": {
            r["key"]: decode_causal_adaptive_hysteresis(
                r["pred_active"], window_sma=5, window_b=full_ad_cfg["B"],
                alpha_hi=full_ad_cfg["alpha_hi"], alpha_lo=full_ad_cfg["alpha_lo"],
                min_span=full_ad_cfg["min_span"],
            )[0]
            for r in test_recs
        },
    }

    overall_rows, per_ex_rows = [], []
    for cname, crecs, pdict in [("Dev6", l2_dev, dev_preds), ("Test54", test_recs, test_preds)]:
        for mname, mp in pdict.items():
            for sr in evaluate_cohort(crecs, mp, tol_ms_list=TOLERANCES_MS):
                overall_rows.append({"cohort": cname, "variant": mname, **sr})
            by_ex = defaultdict(list)
            for r in crecs:
                by_ex[r["exercise"]].append(r)
            for ex in sorted(by_ex.keys()):
                er = by_ex[ex]
                ep = {r["key"]: mp[r["key"]] for r in er}
                es = evaluate_cohort(er, ep, tol_ms_list=[300])[0]
                per_ex_rows.append({
                    "cohort": cname,
                    "variant": mname,
                    "exercise_id": ex,
                    "frozen_dev_tau_high": full_ex_map.get(ex, {"tau_high": 0.65})["tau_high"] if mname == "Exercise_Conditioned_LOSO" else float("nan"),
                    "frozen_dev_tau_low": full_ex_map.get(ex, {"tau_low": 0.35})["tau_low"] if mname == "Exercise_Conditioned_LOSO" else float("nan"),
                    **es,
                })

    save_csv(os.path.join(out_dir, "a3_adaptive_hysteresis_overall.csv"), overall_rows)
    save_csv(os.path.join(out_dir, "a3_adaptive_hysteresis_per_exercise.csv"), per_ex_rows)
    save_csv(os.path.join(out_dir, "a3_fold_adaptive_params.csv"), fold_params)
    return causality_rows


# ------------------------------------------------------------------------------
# 5. TASK A4 (PHASE-ONLY) — CAUSAL PHASE-EXCURSION GATE & STITCHED WORKOUTS
# ------------------------------------------------------------------------------
def compute_phase_excursion_signal(p_raw: np.ndarray, w_e: int = 50) -> np.ndarray:
    """Strictly causal rolling phase excursion (max - min) + std signal over [t-w_e+1 : t+1]."""
    ps = causal_trailing_sma(p_raw, 5)
    s = pd.Series(ps, dtype=np.float64)
    exc = (s.rolling(w_e, min_periods=1).max() - s.rolling(w_e, min_periods=1).min()).to_numpy(dtype=np.float64)
    rstd = s.rolling(w_e, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
    # Blended causal activity indicator in [0, ~1]
    sig = 0.5 * exc + 1.5 * rstd
    return causal_trailing_sma(sig, 5)


def apply_dual_hangover_gate(signal: np.ndarray, e_on: float, e_off: float, hangover_h: int) -> np.ndarray:
    """Dual-threshold hysteresis activity gate with causal hangover timer H."""
    n = len(signal)
    gate = np.zeros(n, dtype=np.float64)
    active = False
    rem = 0
    for t in range(n):
        if signal[t] >= e_on:
            active = True
            rem = hangover_h
        elif active:
            if signal[t] > e_off:
                rem = hangover_h
            else:
                rem -= 1
                if rem <= 0:
                    active = False
        gate[t] = 1.0 if active else 0.0
    return gate


def decode_gated_config_d(p_raw: np.ndarray, gate_mask: np.ndarray = None, min_gap: int = 10) -> list[int]:
    """Config_D (W=5, 0.65/0.35) modulated by causal gate_mask."""
    ps = causal_trailing_sma(p_raw, 5)
    events, armed, last_t = [], False, -100
    for t in range(len(ps)):
        if gate_mask is not None and gate_mask[t] < 0.5:
            armed = False
            continue
        if ps[t] >= 0.65:
            armed = True
        elif armed and ps[t] <= 0.35:
            if (t - last_t) >= min_gap:
                events.append(t)
                last_t = t
            armed = False
    return events


def fit_phase_gate_params(train_recs: list[dict], smoke_test: bool) -> dict:
    w_e_grid = [40, 60] if not smoke_test else [50]
    on_off_pairs = [(0.35, 0.15), (0.40, 0.20), (0.45, 0.20), (0.45, 0.25), (0.50, 0.25)] if not smoke_test else [(0.40, 0.20), (0.45, 0.20)]
    hang_grid = [15, 30, 50] if not smoke_test else [25]

    best_f1 = -1.0
    best_cfg = None
    for w_e in w_e_grid:
        sigs = {r["key"]: compute_phase_excursion_signal(r["pred_full"], w_e=w_e) for r in train_recs}
        for e_on, e_off in on_off_pairs:
            for h in hang_grid:
                f1s = []
                for r in train_recs:
                    gm = apply_dual_hangover_gate(sigs[r["key"]], e_on=e_on, e_off=e_off, hangover_h=h)
                    ev = decode_gated_config_d(r["pred_full"], gate_mask=gm)
                    f1s.append(match_events_hungarian(r["gt_b_full"], ev, tol_frames=15)["f1"])
                mf1 = float(np.mean(f1s))
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_cfg = {"w_e": w_e, "e_on": e_on, "e_off": e_off, "hangover_h": h, "train_f1": mf1}
    return best_cfg


def build_stitched_workouts_with_real_idle(recs: list[dict], group_size: int = 5) -> list[dict]:
    """
    Concatenate each subject's uncropped recordings (preserving real setup & cooldown idle)
    and insert realistic inter-set rest gaps sampled deterministically from that subject's
    own real `valid_mask == 0` idle segments.
    """
    by_sub = defaultdict(list)
    for r in recs:
        by_sub[r["subject"]].append(r)

    rng = np.random.default_rng(RNG_SEED)
    stitched = []

    for sub in sorted(by_sub.keys()):
        s_recs = sorted(by_sub[sub], key=lambda x: x["recording"])
        # Harvest real idle segments (valid_mask == 0) of length >= 20 from this subject
        idle_pool = []
        for sr in s_recs:
            if sr["v_start"] >= 20:
                idle_pool.append((sr["pred_full"][: sr["v_start"]], sr["tgt_full"][: sr["v_start"]], sr["mask_full"][: sr["v_start"]]))
            if sr["T_full"] - sr["v_end"] >= 20:
                idle_pool.append((sr["pred_full"][sr["v_end"] :], sr["tgt_full"][sr["v_end"] :], sr["mask_full"][sr["v_end"] :]))
        if not idle_pool:
            idle_pool.append((np.zeros(50), np.zeros(50), np.zeros(50)))

        chunks = [s_recs[i : i + group_size] for i in range(0, len(s_recs), group_size)]
        for c_idx, chunk in enumerate(chunks):
            p_parts, t_parts, m_parts, gt_b_full = [], [], [], []
            offset = 0
            for idx_in_chunk, c in enumerate(chunk):
                gt_b_full.extend([b + offset for b in c["gt_b_full"]])
                p_parts.append(c["pred_full"])
                t_parts.append(c["tgt_full"])
                m_parts.append(c["mask_full"])
                offset += c["T_full"]

                # Insert sampled real inter-set idle rest between exercises
                if idx_in_chunk < len(chunk) - 1:
                    ip, it, im = idle_pool[int(rng.integers(0, len(idle_pool)))]
                    p_parts.append(ip)
                    t_parts.append(it)
                    m_parts.append(im)
                    offset += len(ip)

            pred_full = np.concatenate(p_parts)
            tgt_full = np.concatenate(t_parts)
            mask_full = np.concatenate(m_parts)
            stitched.append({
                "key": (sub, f"workout_{c_idx+1}", "stitched_multi"),
                "subject": sub,
                "recording": f"workout_{c_idx+1}",
                "exercise": "stitched_multi",
                "T_full": int(len(pred_full)),
                "pred_full": pred_full,
                "tgt_full": tgt_full,
                "mask_full": mask_full,
                "gt_b_full": gt_b_full,
                "idle_minutes": float(np.sum(mask_full == 0) / (FIT3D_FPS * 60.0)),
            })
    return stitched


def get_matched_pred_indices(gt_bounds: list[int], pred_bounds: list[int], tol_frames: int) -> set[int]:
    """Identify which indices in pred_bounds were matched under the exact Hungarian cost matrix."""
    n_gt, n_pred = len(gt_bounds), len(pred_bounds)
    if n_gt == 0 or n_pred == 0:
        return set()
    cost = np.full((n_gt, n_pred), 1e6)
    for i, g in enumerate(gt_bounds):
        for j, pr in enumerate(pred_bounds):
            d = abs(g - pr)
            if d <= tol_frames:
                cost[i, j] = d
    r_ind, c_ind = linear_sum_assignment(cost)
    return {int(c) for r, c in zip(r_ind, c_ind) if cost[r, c] <= tol_frames}


def eval_uncropped_or_stitched(recs: list[dict], gate_masks: dict, preds_by_key: dict, cohort: str, stream_type: str, gate_variant: str) -> list[dict]:
    # Framewise gate classification metrics + idle false-alarm rate
    tp_g = fp_g = fn_g = tn_g = 0
    total_idle_frames = 0
    for r in recs:
        y_t = (r["mask_full"] > 0).astype(int)
        y_p = (gate_masks[r["key"]] >= 0.5).astype(int) if gate_masks is not None else np.ones_like(y_t)
        tp_g += int(np.sum((y_t == 1) & (y_p == 1)))
        fp_g += int(np.sum((y_t == 0) & (y_p == 1)))
        fn_g += int(np.sum((y_t == 1) & (y_p == 0)))
        tn_g += int(np.sum((y_t == 0) & (y_p == 0)))
        total_idle_frames += int(np.sum(r["mask_full"] == 0))

    idle_minutes = max(total_idle_frames / (FIT3D_FPS * 60.0), 1e-9)
    gate_acc = (tp_g + tn_g) / max(1, tp_g + tn_g + fp_g + fn_g)
    gate_f1 = (2.0 * tp_g) / max(1, 2 * tp_g + fp_g + fn_g)

    rows = []
    for sr in evaluate_cohort(recs, preds_by_key, tol_ms_list=TOLERANCES_MS, use_full_gt=True):
        tol_f = TOLERANCES_FRAMES[sr["tolerance_ms"]]
        idle_spurious = 0
        active_spurious = 0
        for r in recs:
            pr_list = preds_by_key[r["key"]]
            res = match_events_hungarian(r["gt_b_full"], pr_list, tol_frames=tol_f)
            matched_idx = get_matched_pred_indices(r["gt_b_full"], pr_list, tol_frames=tol_f)
            assert len(matched_idx) == res["matched"]
            for idx_p, p in enumerate(pr_list):
                if idx_p not in matched_idx:
                    if r["mask_full"][p] == 0:
                        idle_spurious += 1
                    else:
                        active_spurious += 1
        assert idle_spurious + active_spurious == sr["spurious_events"]
        rows.append({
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
    return rows


def run_task_a4(l2_dev: list[dict], test_recs: list[dict], out_dir: str, smoke_test: bool) -> list[dict]:
    print("\n" + "=" * 80)
    print("TASK A4 (PHASE-ONLY): CAUSAL DUAL-THRESHOLD PHASE-EXCURSION GATE & STITCHED")
    print("=" * 80)

    # 1. Causality audit across all 6 dev subjects x 3 cut points = 18 checks
    rng = np.random.default_rng(RNG_SEED)
    causality_rows = []
    dev_subs = sorted({r["subject"] for r in l2_dev})
    for sub in dev_subs:
        rec = next(r for r in l2_dev if r["subject"] == sub)
        stream = rec["pred_full"]
        n = len(stream)
        sig_b = compute_phase_excursion_signal(stream, w_e=50)
        gm_b = apply_dual_hangover_gate(sig_b, e_on=0.40, e_off=0.20, hangover_h=25)
        ev_b = decode_gated_config_d(stream, gate_mask=gm_b)
        for frac in (0.25, 0.50, 0.75):
            t_cut = max(5, min(n - 3, int(n * frac)))
            pert = stream.copy()
            pert[t_cut + 1 :] = rng.uniform(0.0, 1.0, size=n - t_cut - 1)
            sig_p = compute_phase_excursion_signal(pert, w_e=50)
            gm_p = apply_dual_hangover_gate(sig_p, e_on=0.40, e_off=0.20, hangover_h=25)
            ev_p = decode_gated_config_d(pert, gate_mask=gm_p)
            max_diff = max(
                float(np.max(np.abs(sig_b[: t_cut + 1] - sig_p[: t_cut + 1]))),
                float(np.max(np.abs(gm_b[: t_cut + 1] - gm_p[: t_cut + 1]))),
            )
            ev_ok = ([e for e in ev_b if e <= t_cut] == [e for e in ev_p if e <= t_cut])
            assert max_diff == 0.0 and ev_ok
            causality_rows.append({
                "component": "DualPhaseExcursionGate",
                "subject": sub,
                "recording": rec["recording"],
                "t_cut": t_cut,
                "max_abs_diff": max_diff,
                "events_prefix_identical": ev_ok,
                "passed": "PASS",
            })
    save_csv(os.path.join(out_dir, "a4_causality_audit.csv"), causality_rows)
    print(f"  [CAUSALITY PASS] {len(causality_rows)}/{len(causality_rows)} gate checks passed (max_abs_diff = 0.0)")

    # 2. Fold-strict gate parameter tuning on Dev6
    fold_gate_cfgs = {}
    dev_gm, dev_p_ung, dev_p_gated = {}, {}, {}
    for r in l2_dev:
        dev_p_ung[r["key"]] = decode_gated_config_d(r["pred_full"], gate_mask=None)

    for held_sub in dev_subs:
        tr = [r for r in l2_dev if r["subject"] != held_sub]
        ev = [r for r in l2_dev if r["subject"] == held_sub]
        gcfg = fit_phase_gate_params(tr, smoke_test=smoke_test)
        fold_gate_cfgs[held_sub] = gcfg
        for r in ev:
            sig = compute_phase_excursion_signal(r["pred_full"], w_e=gcfg["w_e"])
            gm = apply_dual_hangover_gate(sig, e_on=gcfg["e_on"], e_off=gcfg["e_off"], hangover_h=gcfg["hangover_h"])
            dev_gm[r["key"]] = gm
            dev_p_gated[r["key"]] = decode_gated_config_d(r["pred_full"], gate_mask=gm)

    # Frozen Full-Dev Gate -> Test54
    full_gcfg = fit_phase_gate_params(l2_dev, smoke_test=smoke_test)
    test_gm, test_p_ung, test_p_gated = {}, {}, {}
    for r in test_recs:
        test_p_ung[r["key"]] = decode_gated_config_d(r["pred_full"], gate_mask=None)
        sig = compute_phase_excursion_signal(r["pred_full"], w_e=full_gcfg["w_e"])
        gm = apply_dual_hangover_gate(sig, e_on=full_gcfg["e_on"], e_off=full_gcfg["e_off"], hangover_h=full_gcfg["hangover_h"])
        test_gm[r["key"]] = gm
        test_p_gated[r["key"]] = decode_gated_config_d(r["pred_full"], gate_mask=gm)

    uncropped_rows = []
    uncropped_rows.extend(eval_uncropped_or_stitched(l2_dev, None, dev_p_ung, "Dev6", "Uncropped_Single", "Ungated_ConfigD"))
    uncropped_rows.extend(eval_uncropped_or_stitched(l2_dev, dev_gm, dev_p_gated, "Dev6", "Uncropped_Single", "DualPhaseExcursionGate"))
    uncropped_rows.extend(eval_uncropped_or_stitched(test_recs, None, test_p_ung, "Test54", "Uncropped_Single", "Ungated_ConfigD"))
    uncropped_rows.extend(eval_uncropped_or_stitched(test_recs, test_gm, test_p_gated, "Test54", "Uncropped_Single", "DualPhaseExcursionGate"))
    save_csv(os.path.join(out_dir, "a4_phase_gate_uncropped.csv"), uncropped_rows)

    # 3. Continuous multi-exercise stitched workouts
    gsize = 5 if not smoke_test else 1
    stitched_dev = build_stitched_workouts_with_real_idle(l2_dev, group_size=gsize)
    stitched_test = build_stitched_workouts_with_real_idle(test_recs, group_size=gsize)

    def run_stitched(s_recs, is_dev: bool):
        gm_d, p_u, p_g = {}, {}, {}
        for sr in s_recs:
            p_u[sr["key"]] = decode_gated_config_d(sr["pred_full"], gate_mask=None)
            cfg = fold_gate_cfgs[sr["subject"]] if is_dev else full_gcfg
            sig = compute_phase_excursion_signal(sr["pred_full"], w_e=cfg["w_e"])
            gm = apply_dual_hangover_gate(sig, e_on=cfg["e_on"], e_off=cfg["e_off"], hangover_h=cfg["hangover_h"])
            gm_d[sr["key"]] = gm
            p_g[sr["key"]] = decode_gated_config_d(sr["pred_full"], gate_mask=gm)
        return gm_d, p_u, p_g

    sd_gm, sd_ung, sd_g = run_stitched(stitched_dev, is_dev=True)
    st_gm, st_ung, st_g = run_stitched(stitched_test, is_dev=False)

    stitched_rows = []
    stitched_rows.extend(eval_uncropped_or_stitched(stitched_dev, None, sd_ung, "Dev6", "Stitched_MultiExercise", "Ungated_ConfigD"))
    stitched_rows.extend(eval_uncropped_or_stitched(stitched_dev, sd_gm, sd_g, "Dev6", "Stitched_MultiExercise", "DualPhaseExcursionGate"))
    stitched_rows.extend(eval_uncropped_or_stitched(stitched_test, None, st_ung, "Test54", "Stitched_MultiExercise", "Ungated_ConfigD"))
    stitched_rows.extend(eval_uncropped_or_stitched(stitched_test, st_gm, st_g, "Test54", "Stitched_MultiExercise", "DualPhaseExcursionGate"))
    save_csv(os.path.join(out_dir, "a4_stitched_continuous_workouts.csv"), stitched_rows)

    gate_param_rows = [{"split": k, **v} for k, v in sorted(fold_gate_cfgs.items())] + [{"split": "Frozen_FullDev_Test54", **full_gcfg}]
    save_csv(os.path.join(out_dir, "a4_fold_gate_params.csv"), gate_param_rows)
    return causality_rows


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="ANTIC 2026 Major Revision: Track A Local Runner")
    parser.add_argument("--smoke-test", action="store_true", help="Fast E2E check on 1 recording per subject")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(REPO_ROOT, "outputs", "antic_revision_v1", "track_a_local"),
    )
    args = parser.parse_args()

    t0 = time.time()
    out_dir = os.path.join(args.out_dir, "_smoke_test") if args.smoke_test else args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    paths = {
        "L0": resolve_prediction_path(["artifacts/stage4_real/L0/L0_predictions.csv", "artifacts/stage4_real/predictions/L0/L0_predictions.csv"]),
        "L1": resolve_prediction_path(["artifacts/stage4_real/L1/L1_predictions.csv", "artifacts/stage4_real/predictions/L1/L1_predictions.csv"]),
        "L2": resolve_prediction_path(["artifacts/stage4_real/L2/L2_predictions.csv", "artifacts/stage4_real/predictions/L2/L2_predictions.csv"]),
        "L3_causal": resolve_prediction_path(["artifacts/stage5_antic2026/L3_causal_predictions.csv"]),
        "Test54_L2": resolve_prediction_path(["artifacts/stage5_antic2026/test54_L2_predictions.csv"]),
    }

    models_dev = {
        k: load_recordings(paths[k], smoke_test=args.smoke_test)
        for k in ("L0", "L1", "L2", "L3_causal")
    }
    test_recs = load_recordings(paths["Test54_L2"], smoke_test=args.smoke_test)

    print(f"Track A Local Runner | smoke_test={args.smoke_test} | Dev recs={len(models_dev['L2'])} | Test recs={len(test_recs)}")

    parity = run_task_a1(models_dev, test_recs, out_dir, smoke_test=args.smoke_test)
    run_task_a2(models_dev, out_dir, smoke_test=args.smoke_test)
    a3_caus = run_task_a3(models_dev["L2"], test_recs, out_dir, smoke_test=args.smoke_test)
    a4_caus = run_task_a4(models_dev["L2"], test_recs, out_dir, smoke_test=args.smoke_test)

    manifest = {
        "task_id": "track_a_local",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "cli_args": vars(args),
        "elapsed_sec": time.time() - t0,
        "inputs": {k: {"path": v, "sha256": compute_sha256(v)} for k, v in paths.items()},
        "evaluator_source": os.path.join(REPO_ROOT, "scratch", "run_milestone_e48_5.py"),
        "parity_check": parity,
        "a3_causality_checks": len(a3_caus),
        "a3_causality_all_pass": all(c["passed"] == "PASS" for c in a3_caus),
        "a4_causality_checks": len(a4_caus),
        "a4_causality_all_pass": all(c["passed"] == "PASS" for c in a4_caus),
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[COMPLETE] Track A finished in {manifest['elapsed_sec']:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
