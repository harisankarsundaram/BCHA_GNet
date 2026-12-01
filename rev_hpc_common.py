#!/usr/bin/env python3
"""
Shared Utilities for ANTIC 2026 Major Revision — HPC Track B & Task A4-HPC
=========================================================================
Strict guarantees:
  1. Reuses verbatim evaluator functions from `scratch/run_milestone_e48_5.py` via AST.
  2. Uses authoritative body-centric rotated & torso-normalized `P2` from
     `run_phase22a1_eval_hpc.py::construct_representation` (51-dim).
  3. Strict NumPy 2.x compatibility (no deprecated np.long / np.float / np.int).
  4. Zero data leakage & full reproducibility manifests.
"""

import ast
import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

FIT3D_FPS = 50.0
FRAME_PERIOD_MS = 1000.0 / FIT3D_FPS  # 20.0 ms/frame

DEV_SUBJECTS = ["fit3d_s03", "fit3d_s04", "fit3d_s07", "fit3d_s08", "fit3d_s10", "fit3d_s11"]
TEST_SUBJECTS = ["fit3d_s05", "fit3d_s09"]
ALL_8_SUBJECTS = sorted(DEV_SUBJECTS + TEST_SUBJECTS)

TOLERANCES_MS = [100, 200, 300, 500]
TOLERANCES_FRAMES = {100: 5, 200: 10, 300: 15, 500: 25}

# COCO-17 mapping from Fit3D 25 joints (matches bcha_core/ontology.py)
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
    11,  # 16: R_Ankle
]

CANONICAL_EXERCISES = {
    "squat": "squat",
    "pushup": "push_up",
    "diamond_pushup": "push_up",
    "deadlift": "deadlift",
    "burpees": "burpees",
    "dumbbell_biceps_curls": "bicep_curl",
    "dumbbell_hammer_curls": "bicep_curl",
    "drag_curl": "bicep_curl",
    "dumbbell_curl_trifecta": "bicep_curl",
    "barbell_row": "row",
    "barbell_dead_row": "row",
    "one_arm_row": "row",
    "dumbbell_overhead_shoulder_press": "shoulder_press",
    "neutral_overhead_shoulder_press": "shoulder_press",
    "side_lateral_raise": "lateral_raise",
    "dumbbell_scaptions": "lateral_raise",
    "overhead_trap_raises": "lateral_raise",
    "w_raise": "lateral_raise",
    "barbell_shrug": "shrug",
    "dumbbell_high_pulls": "high_pull",
    "band_pull_apart": "pull_apart",
    "dumbbell_reverse_lunge": "lunge",
    "mule_kick": "mule_kick",
    "clean_and_press": "clean_and_press",
    "man_maker": "man_maker",
    "overhead_extension_thruster": "thruster",
    "standing_ab_twists": "ab_twist",
}


def load_authoritative_evaluator(repo_root: str) -> dict:
    """
    Load exact verbatim evaluator functions strictly from run_milestone_e48_5.py via AST.
    Raises FileNotFoundError if not found (no silent fallbacks).
    """
    candidates = [
        os.path.join(repo_root, "scratch", "run_milestone_e48_5.py"),
        os.path.join(repo_root, "run_milestone_e48_5.py"),
    ]
    e48_5_path = next((p for p in candidates if os.path.isfile(p)), None)
    if e48_5_path is None:
        raise FileNotFoundError(
            f"Authoritative evaluator not found in {candidates}. "
            "Upload scratch/run_milestone_e48_5.py to the HPC root."
        )
    print(f"  [rev_hpc_common] Loaded AST evaluator from: {e48_5_path}", flush=True)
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
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in target_names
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


def load_authoritative_p2_fn(repo_root: str):
    """
    Import `construct_representation` strictly from `run_phase22a1_eval_hpc.py`
    (supporting both HPC root `bcha_core/` and local `Model/bcha_core/`).
    """
    p2_path = os.path.join(repo_root, "run_phase22a1_eval_hpc.py")
    if not os.path.isfile(p2_path):
        raise FileNotFoundError(f"Authoritative P2 extractor not found: {p2_path}")
    bcha_candidates = [repo_root, os.path.join(repo_root, "Model")]
    if not any(os.path.isdir(os.path.join(p, "bcha_core")) for p in bcha_candidates):
        raise FileNotFoundError(f"bcha_core package not found under {bcha_candidates}")
    for p in bcha_candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    from run_phase22a1_eval_hpc import construct_representation

    print(f"  [rev_hpc_common] Loaded construct_representation from: {p2_path}", flush=True)
    return construct_representation


def extract_authoritative_p2(poses_coco_np: np.ndarray, construct_rep_fn, fps: float = FIT3D_FPS) -> dict:
    """
    Compute authoritative body-centric P2 features from COCO-17 3D poses [T, 17, 3].
    Returns {'pos': [T, 51] float32, 'vel': [T, 51] float32}.
    """
    coords = torch.tensor(poses_coco_np, dtype=torch.float32).unsqueeze(0)
    fps_t = torch.tensor([float(fps)], dtype=torch.float32)
    with torch.no_grad():
        rep = construct_rep_fn(coords, "P2", fps_t)
    return {
        "pos": rep["pos"][0].cpu().numpy().astype(np.float32),
        "vel": rep["vel"][0].cpu().numpy().astype(np.float32),
    }


def build_linear_phase_target(num_frames: int, raw_boundaries: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Matches bcha_core/dataset.py::build_fit3d_rep_phase_target(target_type='linear')."""
    phase = np.zeros(num_frames, dtype=np.float64)
    mask = np.zeros(num_frames, dtype=np.float64)
    if not raw_boundaries or len(raw_boundaries) < 2:
        return phase, mask
    for i in range(len(raw_boundaries) - 1):
        b_start = int(raw_boundaries[i])
        b_end = int(raw_boundaries[i + 1])
        if b_start >= b_end or b_start >= num_frames:
            continue
        b_end = min(b_end, num_frames)
        length = float(b_end - b_start)
        for t in range(b_start, b_end):
            phase[t] = (t - b_start) / length
            mask[t] = 1.0
    return phase, mask


def load_fit3d_sequences(
    fit3d_root: str,
    repo_root: str,
    extract_gt_fn,
    construct_rep_fn,
    min_T: int = 40,
    smoke_test: bool = False,
) -> list[dict]:
    """
    Deterministic Fit3D loader across all 8 subjects (216 canonical recordings).
    Extracts authoritative body-centric P2 pos & vel + linear phase target & GT boundaries.
    """
    if not os.path.isdir(fit3d_root):
        raise FileNotFoundError(f"Fit3D directory not found: {fit3d_root}")

    sequences = []
    seq_counter = 0
    allowed_subs = set(DEV_SUBJECTS + TEST_SUBJECTS)

    # Walk deterministically
    rep_dirs = []
    for dp, dn, fns in os.walk(fit3d_root):
        dn[:] = sorted(dn)
        if "rep_ann.json" in fns:
            rep_dirs.append(dp)
    rep_dirs.sort()

    smoke_per_sub_count = defaultdict(int)
    smoke_keep_subs = {"fit3d_s03", "fit3d_s04", "fit3d_s07", "fit3d_s05"}

    for root_dir in rep_dirs:
        sub_name = os.path.basename(root_dir)
        subject_id = sub_name if sub_name.startswith("fit3d_") else f"fit3d_{sub_name}"
        if subject_id not in allowed_subs:
            continue
        if smoke_test and subject_id not in smoke_keep_subs:
            continue

        rep_ann_path = os.path.join(root_dir, "rep_ann.json")
        joints_dir = os.path.join(root_dir, "joints3d_25")
        if not os.path.isdir(joints_dir):
            continue

        with open(rep_ann_path, "r", encoding="utf-8") as f:
            rep_ann = json.load(f)

        for raw_ex in sorted(rep_ann.keys()):
            canonical = CANONICAL_EXERCISES.get(raw_ex.lower(), "warmup")
            if canonical == "warmup":
                continue
            if smoke_test and smoke_per_sub_count[subject_id] >= 2:
                break

            joints_path = os.path.join(joints_dir, f"{raw_ex}.json")
            if not os.path.isfile(joints_path):
                continue

            with open(joints_path, "r", encoding="utf-8") as jf:
                jdata = json.load(jf)
            joints_raw = np.asarray(jdata["joints3d_25"], dtype=np.float32)
            joints_coco = joints_raw[:, FIT3D_TO_COCO_MAP, :]
            num_frames = int(joints_coco.shape[0])
            if num_frames < min_T:
                continue

            raw_bounds = [int(b) for b in rep_ann[raw_ex]]
            target_full, mask_full = build_linear_phase_target(num_frames, raw_bounds)
            v_idx = np.where(mask_full > 0)[0]
            if len(v_idx) < 10:
                continue
            v_start, v_end = int(v_idx[0]), int(v_idx[-1]) + 1
            if np.any(mask_full[v_start:v_end] <= 0):
                continue

            tgt_act = target_full[v_start:v_end]
            gt_b_act = extract_gt_fn(tgt_act, min_gap=10)
            if len(gt_b_act) == 0:
                continue
            gt_b_full = extract_gt_fn(target_full, min_gap=10)

            p2 = extract_authoritative_p2(joints_coco, construct_rep_fn, fps=FIT3D_FPS)
            if not np.all(np.isfinite(p2["vel"])) or not np.all(np.isfinite(p2["pos"])):
                raise ValueError(f"Non-finite P2 values in {subject_id}/{raw_ex}")

            seq_counter += 1
            smoke_per_sub_count[subject_id] += 1
            sequences.append({
                "key": (subject_id, f"seq_{seq_counter}", canonical),
                "signature": (subject_id, canonical, num_frames, int(np.sum(mask_full > 0))),
                "subject": subject_id,
                "seq_id": f"seq_{seq_counter}",
                "exercise": canonical,
                "exercise_raw": raw_ex,
                "T_full": num_frames,
                "T_active": int(v_end - v_start),
                "v_start": v_start,
                "v_end": v_end,
                "poses_coco": joints_coco,
                "p2_pos": p2["pos"],
                "p2_vel": p2["vel"],
                "tgt_full": target_full,
                "mask_full": mask_full,
                "tgt_active": tgt_act,
                "raw_boundaries": raw_bounds,
                "gt_b_active": gt_b_act,
                "gt_b_full": gt_b_full,
            })

    return sequences


def evaluate_cohort_full(
    recs: list[dict],
    preds_by_key: dict,
    match_fn,
    tol_ms_list: list[int] = TOLERANCES_MS,
    use_full_gt: bool = False,
) -> tuple[list[dict], list[dict]]:
    """
    Evaluate predicted boundaries using verbatim `match_events_hungarian`.
    Returns (summary_rows, per_recording_rows).
    """
    subs_order = sorted({r["subject"] for r in recs})
    summary_rows = []
    per_rec_rows = []

    for tol_ms in tol_ms_list:
        tol_f = TOLERANCES_FRAMES[tol_ms]
        matched_tot = missed_tot = spurious_tot = gt_tot = pred_tot = 0
        rec_f1s, rec_precs, rec_recs = [], [], []
        abs_errs_all, signed_errs_all = [], []
        c_errs, c_exact, c_obo = [], [], []
        sub_acc = {s: {"matched": 0, "gt": 0, "pred": 0} for s in subs_order}

        for r in recs:
            gt_b = r["gt_b_full"] if use_full_gt else r["gt_b_active"]
            pr_b = preds_by_key[r["key"]]
            res = match_fn(gt_b, pr_b, tol_frames=tol_f)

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

            sub_acc[r["subject"]]["matched"] += res["matched"]
            sub_acc[r["subject"]]["gt"] += len(gt_b)
            sub_acc[r["subject"]]["pred"] += len(pr_b)

            n_gt_rep = len(gt_b) if use_full_gt else (len(gt_b) + 1)
            n_pr_rep = len(pr_b) if use_full_gt else (len(pr_b) + 1)
            ce = abs(n_pr_rep - n_gt_rep)
            c_errs.append(ce)
            c_exact.append(int(ce == 0))
            c_obo.append(int(ce <= 1))

            per_rec_rows.append({
                "tolerance_ms": tol_ms,
                "subject_id": r["subject"],
                "recording_id": r["seq_id"],
                "exercise_id": r["exercise"],
                "gt_events": len(gt_b),
                "pred_events": len(pr_b),
                "matched": res["matched"],
                "missed": res["missed"],
                "spurious": res["spurious"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1": res["f1"],
                "gt_rep_count": n_gt_rep,
                "pred_rep_count": n_pr_rep,
                "count_abs_error": ce,
                "count_exact": int(ce == 0),
                "count_obo": int(ce <= 1),
                "matched_timing_mae_ms": float(np.mean(abs_list)) if abs_list else float("nan"),
            })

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

        summary_rows.append({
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
        })

    return summary_rows, per_rec_rows


def compute_phase_metrics(tgt_active: np.ndarray, pred_active: np.ndarray) -> dict:
    if np.std(tgt_active) > 1e-8 and np.std(pred_active) > 1e-8:
        r = float(np.corrcoef(tgt_active, pred_active)[0, 1])
        r = r if np.isfinite(r) else 0.0
    else:
        r = 0.0
    mae = float(np.mean(np.abs(tgt_active - pred_active)))
    rmse = float(np.sqrt(np.mean((tgt_active - pred_active) ** 2)))
    diff = np.abs(tgt_active - pred_active)
    circ_mae = float(np.mean(np.minimum(diff, 1.0 - diff)))
    return {"pearson_r": r, "phase_mae": mae, "phase_rmse": rmse, "phase_circ_mae": circ_mae}


def get_matched_pred_indices(gt_bounds: list[int], pred_bounds: list[int], tol_frames: int) -> set[int]:
    n_gt, n_pred = len(gt_bounds), len(pred_bounds)
    if n_gt == 0 or n_pred == 0:
        return set()
    cost = np.full((n_gt, n_pred), 1e6, dtype=np.float64)
    for i, g in enumerate(gt_bounds):
        for j, pr in enumerate(pred_bounds):
            d = abs(g - pr)
            if d <= tol_frames:
                cost[i, j] = d
    r_ind, c_ind = linear_sum_assignment(cost)
    return {int(c) for r, c in zip(r_ind, c_ind) if cost[r, c] <= tol_frames}


def save_csv(filepath: str, rows: list[dict], repo_root: str = None) -> str:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {filepath}")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    disp = os.path.relpath(filepath, repo_root) if repo_root else filepath
    print(f"  [SAVED] {disp} ({len(rows)} rows)", flush=True)
    return filepath


def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit(repo_root: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "UNRESOLVED"


def save_manifest(out_dir: str, task_id: str, repo_root: str, cli_args: dict, extra: dict = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    manifest = {
        "task_id": task_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": get_git_commit(repo_root),
        "cli_args": cli_args,
        "fps": FIT3D_FPS,
        "frame_period_ms": FRAME_PERIOD_MS,
        "dev_subjects": DEV_SUBJECTS,
        "test_subjects": TEST_SUBJECTS,
    }
    if extra:
        manifest.update(extra)
    path = os.path.join(out_dir, "manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return path
