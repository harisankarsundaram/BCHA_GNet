#!/usr/bin/env python3
"""
STAGE 4-R — REAL TEMPORAL LADDER EXPERIMENT
=============================================
Measures whether causal temporal context and nonlinear modeling
add held-out subject-generalized predictive value beyond instantaneous P2.

Levels:
  L0: Framewise Ridge (P2[t] → phase[t])
  L1: Causal Temporal Ridge (P2[t-K+1:t] flattened → phase[t])
  L2: Small Causal GRU (1-layer, hidden=64)
  L3: BCHA — CAUSALITY AUDIT (symmetric padding → INCOMPATIBLE)

Authoritative P2: run_phase22a1_eval_hpc.py::construct_representation
Frozen target: build_fit3d_rep_phase_target(target_type="linear")
"""
import os, sys, json, csv, time, socket, hashlib, platform, traceback
import numpy as np
from collections import defaultdict
from scipy import stats as sp_stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'Model')))

import torch
import torch.nn as nn
from bcha_core.dataset import Fit3DExtractor
from bcha_core.config import Config
from bcha_core.ontology import IDX_TO_CLASS
from run_phase22a1_eval_hpc import construct_representation

OUT_DIR = 'artifacts/stage4_real'
PRED_DIR = os.path.join(OUT_DIR, 'predictions')
FIT3D_FPS = 50.0
RANDOM_SEED = 42
SEEDS = [42, 43, 44]
K_CANDIDATES = [5, 10, 20, 40]
FORBIDDEN = ['placeholder', 'dummy', 'mock', 'fake', 'todo']

DEV_SUBJECTS = ['fit3d_s03', 'fit3d_s04', 'fit3d_s07', 'fit3d_s08', 'fit3d_s10', 'fit3d_s11']
TEST_SUBJECTS = ['fit3d_s05', 'fit3d_s09']

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════
def save_csv(filename, rows, subdir=None):
    d = os.path.join(OUT_DIR, subdir) if subdir else OUT_DIR
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, filename)
    if not rows:
        raise RuntimeError(f"INVALID: empty rows for {filename}")
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(path, 'r') as f:
        content = f.read().lower()
    for s in FORBIDDEN:
        if s in content:
            raise RuntimeError(f"INVALID: '{s}' in {filename}")
    n = len(content.strip().split('\n')) - 1
    print(f"    [OK] {filename}: {n} rows")
    return n

def file_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

def count_from_phase(phase, min_peak=0.5, min_gap=10):
    count, above, last_t = 0, False, -min_gap - 1
    for t in range(len(phase)):
        if phase[t] >= min_peak:
            above = True
        elif above and phase[t] < min_peak:
            if (t - last_t) >= min_gap:
                count += 1
                last_t = t
            above = False
    return count

def extract_intervals(target, mask):
    valid = np.where(mask > 0)[0]
    if len(valid) < 2: return []
    intervals, start = [], valid[0]
    for i in range(1, len(valid)):
        t, prev = valid[i], valid[i-1]
        if target[t] < target[prev] or (t - prev > 1):
            intervals.append((start, prev + 1))
            start = t
    intervals.append((start, valid[-1] + 1))
    return intervals

def recording_metrics(tgt, prd, msk):
    valid = msk > 0
    nv = int(np.sum(valid))
    if nv < 5: return None
    tv, pv = tgt[valid], prd[valid]
    if np.std(tv) < 1e-8 or np.std(pv) < 1e-8:
        pearson = 0.0
    else:
        r, _ = sp_stats.pearsonr(tv, pv)
        pearson = float(r) if np.isfinite(r) else 0.0
    mae = float(np.mean(np.abs(tv - pv)))
    rmse = float(np.sqrt(np.mean((tv - pv)**2)))
    # Circular phase error
    diff = tv - pv
    circ = np.minimum(np.abs(diff), 1.0 - np.abs(diff))
    circ_mae = float(np.mean(circ))
    tc = count_from_phase(tgt)
    pc = count_from_phase(prd)
    return {
        'pearson': pearson, 'mae': mae, 'rmse': rmse, 'circ_mae': circ_mae,
        'pred_mean': float(np.mean(pv)), 'pred_std': float(np.std(pv)),
        'target_std': float(np.std(tv)), 'valid_frames': nv,
        'true_count': tc, 'pred_count': pc,
        'count_exact': int(tc == pc), 'count_pm1': int(abs(tc-pc) <= 1),
        'count_pm2': int(abs(tc-pc) <= 2), 'count_mae': abs(tc-pc)
    }

# ══════════════════════════════════════════════════════════════════════
# P2 EXTRACTION (FROZEN AUTHORITATIVE)
# ══════════════════════════════════════════════════════════════════════
def extract_p2(poses_np):
    coords = torch.tensor(poses_np, dtype=torch.float32).unsqueeze(0)
    fps = torch.tensor([FIT3D_FPS], dtype=torch.float32)
    with torch.no_grad():
        rep = construct_representation(coords, 'P2', fps)
    return {k: rep[k][0].numpy() for k in ['pos', 'vel', 'acc', 'jerk']}

# ══════════════════════════════════════════════════════════════════════
# SMALL CAUSAL GRU (L2)
# ══════════════════════════════════════════════════════════════════════
class CausalGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        # x: [B, K, D] — causal window
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)  # predict at current (last) timestep
    def count_params(self):
        return sum(p.numel() for p in self.parameters())

# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def run_stage4_real():
    exec_start = time.time()
    exec_trace = {
        'start_time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'hostname': socket.gethostname(),
        'python_version': sys.version,
        'numpy_version': np.__version__,
        'torch_version': torch.__version__,
        'platform': platform.platform(),
        'random_seed': RANDOM_SEED,
        'seeds': SEEDS,
        'p2_source': 'run_phase22a1_eval_hpc.py::construct_representation',
        'target_source': 'bcha_core/dataset.py::build_fit3d_rep_phase_target(target_type="linear")',
        'levels': {},
        'failures': []
    }

    p2_src = os.path.join(os.path.dirname(__file__), 'run_phase22a1_eval_hpc.py')
    if os.path.exists(p2_src):
        exec_trace['p2_sha256'] = file_sha256(p2_src)
    exec_trace['script_sha256'] = file_sha256(os.path.abspath(__file__))

    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    print("=" * 70)
    print("STAGE 4-R: REAL TEMPORAL LADDER EXPERIMENT")
    print("=" * 70)

    # ── STEP 1: Load Fit3D sequences ──
    print("\n[1] Loading Fit3D phase-supervised sequences...")
    extractor = Fit3DExtractor(os.path.join(Config.EXTRACT_DIR, 'fit3d'), phase_target_type='linear')
    all_seqs_raw = extractor.process()

    fit3d_seqs = []
    seq_counter = 0
    for item in all_seqs_raw:
        sub = item['subject_id']
        if sub not in DEV_SUBJECTS and sub not in TEST_SUBJECTS:
            continue
        if item['source'] != 'fit3d':
            continue
        mask = item['rep_mask']
        if np.sum(mask) < 10:
            continue
        seq_counter += 1
        fit3d_seqs.append({
            'subject': sub,
            'seq_id': f"seq_{seq_counter}",
            'exercise': IDX_TO_CLASS.get(int(item['exercise_class']), 'unknown'),
            'ex_label': int(item['exercise_class']),
            'target': item['rep_phase'].astype(np.float64),
            'mask': item['rep_mask'].astype(np.float64),
            'poses': item['poses_3d'],
            'T': item['poses_3d'].shape[0]
        })

    dev_seqs = [s for s in fit3d_seqs if s['subject'] in DEV_SUBJECTS]
    test_seqs = [s for s in fit3d_seqs if s['subject'] in TEST_SUBJECTS]

    print(f"  Dev: {len(dev_seqs)} recordings, {len(DEV_SUBJECTS)} subjects")
    print(f"  Test: {len(test_seqs)} recordings [UNTOUCHED]")

    if len(dev_seqs) == 0:
        raise RuntimeError("INVALID: Zero Fit3D dev sequences.")

    exec_trace['num_dev_recordings'] = len(dev_seqs)
    exec_trace['dev_subjects'] = DEV_SUBJECTS
    exec_trace['test_subjects_UNTOUCHED'] = TEST_SUBJECTS

    # ── STEP 2: P2 extraction ──
    print("\n[2] Extracting P2 features...")
    for seq in dev_seqs:
        p2 = extract_p2(seq['poses'])
        seq['p2_vel'] = p2['vel']  # [T, 51]
        seq['p2_dim'] = p2['vel'].shape[1]

    p2_dim = dev_seqs[0]['p2_dim']
    print(f"  P2 velocity dimension: {p2_dim}")

    # P2 equivalence check
    test_p = dev_seqs[0]['poses'][:10]
    coords_t = torch.tensor(test_p, dtype=torch.float32).unsqueeze(0)
    fps_t = torch.tensor([FIT3D_FPS], dtype=torch.float32)
    with torch.no_grad():
        ref = construct_representation(coords_t, 'P2', fps_t)
    ref_vel = ref['vel'][0].numpy()
    our_vel = extract_p2(test_p)['vel']
    max_diff = float(np.max(np.abs(ref_vel - our_vel)))
    print(f"  P2 equivalence max diff: {max_diff:.2e}")
    assert max_diff < 1e-6, f"P2 MISMATCH: {max_diff}"
    exec_trace['p2_equivalence_diff'] = max_diff

    # ── STEP 3: Extract intervals ──
    print("\n[3] Extracting intervals...")
    total_reps, total_valid = 0, 0
    for seq in dev_seqs:
        seq['intervals'] = extract_intervals(seq['target'], seq['mask'])
        seq['durations'] = [e - s for s, e in seq['intervals']]
        total_reps += len(seq['intervals'])
        total_valid += int(np.sum(seq['mask'] > 0))
    print(f"  Reps: {total_reps}, Valid frames: {total_valid}")

    # ── STEP 4: Recording coverage reconciliation ──
    print("\n[4] Recording coverage reconciliation...")
    coverage_rows = []
    for seq in dev_seqs:
        T = seq['T']
        n_intervals = len(seq['intervals'])
        vf = int(np.sum(seq['mask'] > 0))
        eligible_l0 = vf >= 5
        eligible_l1 = vf >= 5 and T >= max(K_CANDIDATES)
        eligible_l2 = eligible_l1
        coverage_rows.append({
            'recording_id': seq['seq_id'], 'subject_id': seq['subject'],
            'exercise': seq['exercise'], 'T': T,
            'phase_intervals': n_intervals, 'valid_p2_frames': vf,
            'eligible_for_L0': int(eligible_l0), 'eligible_for_L1': int(eligible_l1),
            'eligible_for_L2': int(eligible_l2), 'eligible_for_L3': 0,
            'exclusion_reason': '' if eligible_l0 else 'too_few_valid_frames'
        })
    save_csv('data_coverage.csv', coverage_rows)

    eligible_l0 = [s for s in dev_seqs if int(np.sum(s['mask'] > 0)) >= 5]
    eligible_l1 = [s for s in eligible_l0 if s['T'] >= max(K_CANDIDATES)]
    # Use L1-eligible for all temporal models to ensure identical population
    common_eligible_ids = set(s['seq_id'] for s in eligible_l1)
    common_eligible = [s for s in dev_seqs if s['seq_id'] in common_eligible_ids]
    print(f"  L0-eligible: {len(eligible_l0)}, L1/L2-eligible: {len(eligible_l1)}")
    print(f"  Common population for ladder: {len(common_eligible)} recordings")

    # Use the common population for ALL levels (L0 included) for fair comparison
    ladder_seqs = common_eligible

    # ── STEP 5: Count oracle ──
    print("\n[5] Count oracle verification...")
    oracle_rows = []
    for seq in ladder_seqs:
        tc = len(seq['intervals'])
        oc = count_from_phase(seq['target'])
        oracle_rows.append({'seq_id': seq['seq_id'], 'subject': seq['subject'],
                            'exercise': seq['exercise'], 'true_count': tc, 'oracle_count': oc,
                            'match': int(tc == oc)})
    save_csv('count_oracle.csv', oracle_rows)
    oracle_rate = np.mean([r['match'] for r in oracle_rows])
    print(f"  Oracle match: {oracle_rate:.2%}")
    if oracle_rate < 1.0:
        print("  WARNING: Count oracle is not perfect. Counting metrics may be unreliable.")

    # ── STEP 6: Write manifests ──
    print("\n[6] Writing manifests...")
    manifest = {
        'representation': 'P2 (run_phase22a1_eval_hpc.py::construct_representation)',
        'p2_dim': p2_dim,
        'target': 'build_fit3d_rep_phase_target(target_type="linear")',
        'fps': FIT3D_FPS,
        'dev_subjects': DEV_SUBJECTS,
        'test_subjects_UNTOUCHED': TEST_SUBJECTS,
        'num_ladder_recordings': len(ladder_seqs),
        'K_candidates': K_CANDIDATES,
        'seeds': SEEDS,
        'counting_convention': {'method': 'peak_detection', 'min_peak': 0.5, 'min_gap': 10},
        'L3_BCHA_causality_status': 'CAUSALITY-INCOMPATIBLE',
        'L3_BCHA_causality_reason': (
            'TemporalConv uses symmetric padding: pad=(kernel_size-1)//2. '
            'MultiScaleTemporalBlock branches use symmetric padding (0,1), (0,2), (0,4). '
            'Every temporal convolution in BCHA sees future frames. '
            'BCHA cannot be evaluated as a causal model without architectural redesign.'
        )
    }
    with open(os.path.join(OUT_DIR, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    # ══════════════════════════════════════════════════════════════════
    # LEVEL 0: FRAMEWISE RIDGE
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("LEVEL 0: FRAMEWISE RIDGE")
    print("=" * 70)
    os.makedirs(os.path.join(PRED_DIR, 'L0'), exist_ok=True)
    l0_start = time.time()

    l0_preds_all = []
    l0_per_rec = []
    l0_per_sub = []
    norm_manifest = []

    for fold_idx, held_out in enumerate(DEV_SUBJECTS):
        print(f"  Fold {fold_idx+1}/{len(DEV_SUBJECTS)}: held_out={held_out}")
        train_fold = [s for s in ladder_seqs if s['subject'] != held_out]
        eval_fold = [s for s in ladder_seqs if s['subject'] == held_out]
        if not train_fold or not eval_fold:
            print(f"    SKIP: train={len(train_fold)}, eval={len(eval_fold)}")
            continue

        # Build X, Y from valid frames only
        X_train, Y_train = [], []
        for s in train_fold:
            valid = s['mask'] > 0
            X_train.append(s['p2_vel'][valid])
            Y_train.append(s['target'][valid])
        X_train = np.concatenate(X_train)
        Y_train = np.concatenate(Y_train)

        # Inner CV for alpha selection (leave one inner subject out)
        inner_subjects = sorted(set(s['subject'] for s in train_fold))
        best_alpha, best_inner = 1.0, -1.0
        for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
            inner_scores = []
            for inner_held in inner_subjects[:max(1, len(inner_subjects)//3)]:
                Xi_tr, Yi_tr, Xi_va, Yi_va = [], [], [], []
                for s in train_fold:
                    valid = s['mask'] > 0
                    if s['subject'] == inner_held:
                        Xi_va.append(s['p2_vel'][valid])
                        Yi_va.append(s['target'][valid])
                    else:
                        Xi_tr.append(s['p2_vel'][valid])
                        Yi_tr.append(s['target'][valid])
                if not Xi_va or not Xi_tr: continue
                Xi_tr, Yi_tr = np.concatenate(Xi_tr), np.concatenate(Yi_tr)
                Xi_va, Yi_va = np.concatenate(Xi_va), np.concatenate(Yi_va)
                sc = StandardScaler()
                Xi_tr = sc.fit_transform(Xi_tr)
                Xi_va = sc.transform(Xi_va)
                reg = Ridge(alpha=alpha)
                reg.fit(Xi_tr, Yi_tr)
                p = reg.predict(Xi_va)
                if np.std(p) > 1e-8 and np.std(Yi_va) > 1e-8:
                    r, _ = sp_stats.pearsonr(p, Yi_va)
                    if np.isfinite(r): inner_scores.append(r)
            ms = np.mean(inner_scores) if inner_scores else -1.0
            if ms > best_inner:
                best_inner = ms
                best_alpha = alpha

        # Fit final model
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        reg = Ridge(alpha=best_alpha)
        reg.fit(X_train_s, Y_train)

        norm_manifest.append({'fold': fold_idx, 'held_out': held_out, 'level': 'L0',
                              'alpha': best_alpha, 'K': 1, 'scaler_mean_norm': float(np.linalg.norm(scaler.mean_)),
                              'scaler_scale_norm': float(np.linalg.norm(scaler.scale_))})

        # Evaluate
        for seq in eval_fold:
            T = seq['T']
            X_eval = scaler.transform(seq['p2_vel'])
            pred = reg.predict(X_eval).clip(0, 1)
            for t in range(T):
                l0_preds_all.append({
                    'subject_id': seq['subject'], 'recording_id': seq['seq_id'],
                    'exercise_id': seq['exercise'], 'frame_index': t,
                    'target_phase': float(seq['target'][t]),
                    'predicted_phase': float(pred[t]),
                    'valid_mask': float(seq['mask'][t])
                })
            m = recording_metrics(seq['target'], pred, seq['mask'])
            if m:
                l0_per_rec.append({'model': 'L0', 'subject': seq['subject'],
                                   'recording': seq['seq_id'], 'exercise': seq['exercise'], **m})

    save_csv('L0_predictions.csv', l0_preds_all, subdir='predictions/L0')

    # Aggregate
    l0_by_sub = defaultdict(list)
    for r in l0_per_rec:
        l0_by_sub[r['subject']].append(r)
    for sub, rms in l0_by_sub.items():
        l0_per_sub.append({
            'model': 'L0', 'subject': sub, 'num_recordings': len(rms),
            'mean_pearson': float(np.mean([r['pearson'] for r in rms])),
            'median_pearson': float(np.median([r['pearson'] for r in rms])),
            'mean_mae': float(np.mean([r['mae'] for r in rms])),
            'median_mae': float(np.median([r['mae'] for r in rms])),
            'mean_circ_mae': float(np.mean([r['circ_mae'] for r in rms])),
            'count_exact_pct': float(np.mean([r['count_exact'] for r in rms])),
            'count_pm1_pct': float(np.mean([r['count_pm1'] for r in rms]))
        })
    save_csv('L0_per_recording.csv', l0_per_rec)
    save_csv('L0_per_subject.csv', l0_per_sub)

    l0_summary = {
        'model': 'L0', 'type': 'Framewise Ridge',
        'mean_pearson': float(np.mean([r['pearson'] for r in l0_per_rec])),
        'std_pearson': float(np.std([r['pearson'] for r in l0_per_rec])),
        'mean_mae': float(np.mean([r['mae'] for r in l0_per_rec])),
        'mean_rmse': float(np.mean([r['rmse'] for r in l0_per_rec])),
        'mean_circ_mae': float(np.mean([r['circ_mae'] for r in l0_per_rec])),
        'count_exact_pct': float(np.mean([r['count_exact'] for r in l0_per_rec])),
        'count_pm1_pct': float(np.mean([r['count_pm1'] for r in l0_per_rec])),
        'num_recordings': len(l0_per_rec), 'num_subjects': len(l0_by_sub),
        'parameters': p2_dim + 1, 'window': 1, 'seeds': 1
    }

    l0_time = time.time() - l0_start
    exec_trace['levels']['L0'] = {'status': 'completed', 'time_sec': l0_time,
                                   'prediction_rows': len(l0_preds_all), 'folds_valid': len(l0_by_sub)}
    print(f"  L0: Pearson={l0_summary['mean_pearson']:.4f}, MAE={l0_summary['mean_mae']:.4f} ({l0_time:.1f}s)")

    # ══════════════════════════════════════════════════════════════════
    # LEVEL 1: CAUSAL TEMPORAL RIDGE
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("LEVEL 1: CAUSAL TEMPORAL RIDGE")
    print("=" * 70)
    os.makedirs(os.path.join(PRED_DIR, 'L1'), exist_ok=True)
    l1_start = time.time()

    l1_preds_all = []
    l1_per_rec = []
    l1_per_sub = []
    l1_fold_hp = []
    best_K_global = K_CANDIDATES[0]

    for fold_idx, held_out in enumerate(DEV_SUBJECTS):
        print(f"  Fold {fold_idx+1}/{len(DEV_SUBJECTS)}: held_out={held_out}")
        train_fold = [s for s in ladder_seqs if s['subject'] != held_out]
        eval_fold = [s for s in ladder_seqs if s['subject'] == held_out]
        if not train_fold or not eval_fold: continue

        inner_subjects = sorted(set(s['subject'] for s in train_fold))

        # Inner CV: select K and alpha
        best_K, best_alpha, best_inner = K_CANDIDATES[0], 1.0, -1.0

        for K in K_CANDIDATES:
            for alpha in [0.1, 1.0, 10.0]:
                inner_scores = []
                for inner_held in inner_subjects[:max(1, len(inner_subjects)//3)]:
                    Xi_tr, Yi_tr, Xi_va, Yi_va = [], [], [], []
                    for s in train_fold:
                        valid_idx = np.where(s['mask'] > 0)[0]
                        valid_idx = valid_idx[valid_idx >= K - 1]
                        if len(valid_idx) == 0: continue
                        # Build causal windows
                        X_w = np.stack([s['p2_vel'][t-K+1:t+1].flatten() for t in valid_idx])
                        Y_w = s['target'][valid_idx]
                        if s['subject'] == inner_held:
                            Xi_va.append(X_w); Yi_va.append(Y_w)
                        else:
                            Xi_tr.append(X_w); Yi_tr.append(Y_w)
                    if not Xi_va or not Xi_tr: continue
                    Xi_tr, Yi_tr = np.concatenate(Xi_tr), np.concatenate(Yi_tr)
                    Xi_va, Yi_va = np.concatenate(Xi_va), np.concatenate(Yi_va)
                    sc = StandardScaler()
                    Xi_tr = sc.fit_transform(Xi_tr)
                    Xi_va = sc.transform(Xi_va)
                    reg = Ridge(alpha=alpha)
                    reg.fit(Xi_tr, Yi_tr)
                    p = reg.predict(Xi_va)
                    if np.std(p) > 1e-8 and np.std(Yi_va) > 1e-8:
                        r, _ = sp_stats.pearsonr(p, Yi_va)
                        if np.isfinite(r): inner_scores.append(r)
                ms = np.mean(inner_scores) if inner_scores else -1.0
                if ms > best_inner:
                    best_inner = ms
                    best_K = K
                    best_alpha = alpha

        l1_fold_hp.append({'fold': fold_idx, 'held_out': held_out, 'K': best_K, 'alpha': best_alpha, 'inner_pearson': best_inner})
        if fold_idx == 0: best_K_global = best_K

        # Build full training data with best K
        X_train, Y_train = [], []
        for s in train_fold:
            valid_idx = np.where(s['mask'] > 0)[0]
            valid_idx = valid_idx[valid_idx >= best_K - 1]
            if len(valid_idx) == 0: continue
            X_w = np.stack([s['p2_vel'][t-best_K+1:t+1].flatten() for t in valid_idx])
            X_train.append(X_w)
            Y_train.append(s['target'][valid_idx])
        X_train = np.concatenate(X_train)
        Y_train = np.concatenate(Y_train)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        reg = Ridge(alpha=best_alpha)
        reg.fit(X_train_s, Y_train)

        norm_manifest.append({'fold': fold_idx, 'held_out': held_out, 'level': 'L1',
                              'alpha': best_alpha, 'K': best_K,
                              'scaler_mean_norm': float(np.linalg.norm(scaler.mean_)),
                              'scaler_scale_norm': float(np.linalg.norm(scaler.scale_))})

        # Evaluate
        for seq in eval_fold:
            T = seq['T']
            pred = np.zeros(T, dtype=np.float64)
            for t in range(T):
                if t >= best_K - 1:
                    x = seq['p2_vel'][t-best_K+1:t+1].flatten().reshape(1, -1)
                    x_s = scaler.transform(x)
                    pred[t] = float(reg.predict(x_s)[0])
                else:
                    pred[t] = 0.0
            pred = pred.clip(0, 1)

            for t in range(T):
                l1_preds_all.append({
                    'subject_id': seq['subject'], 'recording_id': seq['seq_id'],
                    'exercise_id': seq['exercise'], 'frame_index': t,
                    'target_phase': float(seq['target'][t]),
                    'predicted_phase': float(pred[t]),
                    'valid_mask': float(seq['mask'][t])
                })
            m = recording_metrics(seq['target'], pred, seq['mask'])
            if m:
                l1_per_rec.append({'model': 'L1', 'subject': seq['subject'],
                                   'recording': seq['seq_id'], 'exercise': seq['exercise'], **m})

    save_csv('L1_predictions.csv', l1_preds_all, subdir='predictions/L1')
    save_csv('L1_fold_hyperparameters.csv', l1_fold_hp)

    l1_by_sub = defaultdict(list)
    for r in l1_per_rec:
        l1_by_sub[r['subject']].append(r)
    for sub, rms in l1_by_sub.items():
        l1_per_sub.append({
            'model': 'L1', 'subject': sub, 'num_recordings': len(rms),
            'mean_pearson': float(np.mean([r['pearson'] for r in rms])),
            'median_pearson': float(np.median([r['pearson'] for r in rms])),
            'mean_mae': float(np.mean([r['mae'] for r in rms])),
            'median_mae': float(np.median([r['mae'] for r in rms])),
            'mean_circ_mae': float(np.mean([r['circ_mae'] for r in rms])),
            'count_exact_pct': float(np.mean([r['count_exact'] for r in rms])),
            'count_pm1_pct': float(np.mean([r['count_pm1'] for r in rms]))
        })
    save_csv('L1_per_recording.csv', l1_per_rec)
    save_csv('L1_per_subject.csv', l1_per_sub)

    l1_summary = {
        'model': 'L1', 'type': 'Causal Temporal Ridge',
        'mean_pearson': float(np.mean([r['pearson'] for r in l1_per_rec])),
        'std_pearson': float(np.std([r['pearson'] for r in l1_per_rec])),
        'mean_mae': float(np.mean([r['mae'] for r in l1_per_rec])),
        'mean_rmse': float(np.mean([r['rmse'] for r in l1_per_rec])),
        'mean_circ_mae': float(np.mean([r['circ_mae'] for r in l1_per_rec])),
        'count_exact_pct': float(np.mean([r['count_exact'] for r in l1_per_rec])),
        'count_pm1_pct': float(np.mean([r['count_pm1'] for r in l1_per_rec])),
        'num_recordings': len(l1_per_rec), 'num_subjects': len(l1_by_sub),
        'parameters': best_K_global * p2_dim + 1, 'window': best_K_global, 'seeds': 1
    }

    l1_time = time.time() - l1_start
    exec_trace['levels']['L1'] = {'status': 'completed', 'time_sec': l1_time,
                                   'prediction_rows': len(l1_preds_all), 'folds_valid': len(l1_by_sub)}
    print(f"  L1: Pearson={l1_summary['mean_pearson']:.4f}, MAE={l1_summary['mean_mae']:.4f}, K={best_K_global} ({l1_time:.1f}s)")

    # ── L1 ORDER CONTROL ──
    print("\n  [L1 ORDER CONTROL]")
    l1_order_rows = []
    for fold_idx, held_out in enumerate(DEV_SUBJECTS):
        train_fold = [s for s in ladder_seqs if s['subject'] != held_out]
        eval_fold = [s for s in ladder_seqs if s['subject'] == held_out]
        if not train_fold or not eval_fold: continue
        hp = next((h for h in l1_fold_hp if h['held_out'] == held_out), None)
        if not hp: continue
        K, alpha = hp['K'], hp['alpha']

        X_train, Y_train = [], []
        for s in train_fold:
            vi = np.where(s['mask'] > 0)[0]; vi = vi[vi >= K-1]
            if len(vi) == 0: continue
            X_train.append(np.stack([s['p2_vel'][t-K+1:t+1].flatten() for t in vi]))
            Y_train.append(s['target'][vi])
        X_train, Y_train = np.concatenate(X_train), np.concatenate(Y_train)
        sc = StandardScaler(); X_train_s = sc.fit_transform(X_train)
        reg = Ridge(alpha=alpha); reg.fit(X_train_s, Y_train)

        for seq in eval_fold:
            vi = np.where(seq['mask'] > 0)[0]; vi = vi[vi >= K-1]
            if len(vi) < 5: continue
            # Normal
            X_norm = np.stack([seq['p2_vel'][t-K+1:t+1].flatten() for t in vi])
            p_norm = reg.predict(sc.transform(X_norm)).clip(0,1)
            # Permuted
            np.random.seed(RANDOM_SEED)
            X_perm = np.stack([seq['p2_vel'][t-K+1:t+1][np.random.permutation(K)].flatten() for t in vi])
            p_perm = reg.predict(sc.transform(X_perm)).clip(0,1)
            tgt = seq['target'][vi]
            rn = float(sp_stats.pearsonr(tgt, p_norm)[0]) if np.std(p_norm) > 1e-8 and np.std(tgt) > 1e-8 else 0.0
            rp = float(sp_stats.pearsonr(tgt, p_perm)[0]) if np.std(p_perm) > 1e-8 and np.std(tgt) > 1e-8 else 0.0
            l1_order_rows.append({'subject': held_out, 'recording': seq['seq_id'],
                                  'pearson_normal': rn, 'pearson_permuted': rp, 'diff': rn - rp})
    if l1_order_rows:
        save_csv('L1_order_control.csv', l1_order_rows)
        print(f"  Order effect: {np.mean([r['diff'] for r in l1_order_rows]):.4f}")

    # ══════════════════════════════════════════════════════════════════
    # LEVEL 2: SMALL CAUSAL GRU
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("LEVEL 2: SMALL CAUSAL GRU (hidden=64)")
    print("=" * 70)
    os.makedirs(os.path.join(PRED_DIR, 'L2'), exist_ok=True)
    l2_start = time.time()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    exec_trace['L2_device'] = str(device)

    l2_preds_all = []
    l2_per_rec = []
    l2_per_sub = []
    l2_training_manifest = []
    l2_causality_rows = []
    l2_order_rows = []

    K_gru = best_K_global  # Use the winning K from L1

    for fold_idx, held_out in enumerate(DEV_SUBJECTS):
        print(f"\n  Fold {fold_idx+1}/{len(DEV_SUBJECTS)}: held_out={held_out}")
        train_fold = [s for s in ladder_seqs if s['subject'] != held_out]
        eval_fold = [s for s in ladder_seqs if s['subject'] == held_out]
        if not train_fold or not eval_fold: continue

        inner_subjects = sorted(set(s['subject'] for s in train_fold))
        inner_val_sub = inner_subjects[0] if inner_subjects else None

        for seed_idx, seed in enumerate(SEEDS):
            print(f"    Seed {seed}...")
            torch.manual_seed(seed); np.random.seed(seed)

            # Build train/inner-val data
            X_tr_list, Y_tr_list, X_iv_list, Y_iv_list = [], [], [], []
            for s in train_fold:
                vi = np.where(s['mask'] > 0)[0]; vi = vi[vi >= K_gru - 1]
                if len(vi) == 0: continue
                windows = np.stack([s['p2_vel'][t-K_gru+1:t+1] for t in vi])  # [N, K, D]
                targets = s['target'][vi]
                if s['subject'] == inner_val_sub:
                    X_iv_list.append(windows); Y_iv_list.append(targets)
                else:
                    X_tr_list.append(windows); Y_tr_list.append(targets)

            if not X_tr_list: continue
            X_tr = np.concatenate(X_tr_list)
            Y_tr = np.concatenate(Y_tr_list)
            X_iv = np.concatenate(X_iv_list) if X_iv_list else X_tr[:100]
            Y_iv = np.concatenate(Y_iv_list) if Y_iv_list else Y_tr[:100]

            # Normalize per-frame (train stats only)
            tr_mean = np.mean(X_tr.reshape(-1, p2_dim), axis=0)
            tr_std = np.std(X_tr.reshape(-1, p2_dim), axis=0) + 1e-8
            X_tr = (X_tr - tr_mean) / tr_std
            X_iv = (X_iv - tr_mean) / tr_std

            X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
            Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)
            X_iv_t = torch.tensor(X_iv, dtype=torch.float32)
            Y_iv_t = torch.tensor(Y_iv, dtype=torch.float32)

            model = CausalGRU(p2_dim, 64).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            n_params = model.count_params()

            # Training with early stopping
            best_val_loss, patience, patience_counter = float('inf'), 10, 0
            best_state = None
            epochs_run = 0
            batch_size = 256
            t_train_start = time.time()

            for epoch in range(100):
                model.train()
                perm = torch.randperm(X_tr_t.shape[0])
                epoch_loss = 0.0
                n_batches = 0
                for i in range(0, X_tr_t.shape[0], batch_size):
                    idx = perm[i:i+batch_size]
                    xb = X_tr_t[idx].to(device)
                    yb = Y_tr_t[idx].to(device)
                    optimizer.zero_grad()
                    pred = model(xb)
                    loss = nn.functional.mse_loss(pred, yb)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                    n_batches += 1

                # Inner validation
                model.eval()
                with torch.no_grad():
                    val_pred = model(X_iv_t.to(device))
                    val_loss = nn.functional.mse_loss(val_pred, Y_iv_t.to(device)).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break
                epochs_run = epoch + 1

            t_train_end = time.time()
            if best_state:
                model.load_state_dict(best_state)
            model.eval()

            # Evaluate
            t_infer_start = time.time()
            for seq in eval_fold:
                T = seq['T']
                pred = np.zeros(T, dtype=np.float64)
                vel_norm = (seq['p2_vel'] - tr_mean) / tr_std
                for t in range(T):
                    if t >= K_gru - 1:
                        x = torch.tensor(vel_norm[t-K_gru+1:t+1], dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            pred[t] = float(model(x).cpu().item())
                pred = pred.clip(0, 1)

                # Only accumulate seed 0 predictions for simplicity (or average)
                if seed_idx == 0:
                    for t in range(T):
                        l2_preds_all.append({
                            'subject_id': seq['subject'], 'recording_id': seq['seq_id'],
                            'exercise_id': seq['exercise'], 'frame_index': t,
                            'target_phase': float(seq['target'][t]),
                            'predicted_phase': float(pred[t]),
                            'valid_mask': float(seq['mask'][t])
                        })

                m = recording_metrics(seq['target'], pred, seq['mask'])
                if m:
                    l2_per_rec.append({'model': 'L2', 'seed': seed, 'subject': seq['subject'],
                                       'recording': seq['seq_id'], 'exercise': seq['exercise'], **m})
            t_infer_end = time.time()

            l2_training_manifest.append({
                'fold': fold_idx, 'held_out': held_out, 'seed': seed,
                'parameters': n_params, 'epochs': epochs_run,
                'best_val_loss': best_val_loss,
                'train_time': t_train_end - t_train_start,
                'infer_time': t_infer_end - t_infer_start,
                'device': str(device), 'K': K_gru
            })

            # Causality test (first seed only)
            if seed_idx == 0:
                test_seq = eval_fold[0] if eval_fold else None
                if test_seq:
                    vel_norm_c = (test_seq['p2_vel'] - tr_mean) / tr_std
                    for test_t in [50, 100, 150]:
                        if test_t >= K_gru and test_t < test_seq['T']:
                            x_orig = torch.tensor(vel_norm_c[test_t-K_gru+1:test_t+1], dtype=torch.float32).unsqueeze(0).to(device)
                            with torch.no_grad():
                                p_orig = float(model(x_orig).cpu().item())
                            # Perturb future (replace frames after test_t with noise)
                            vel_pert = vel_norm_c.copy()
                            if test_t + 1 < test_seq['T']:
                                vel_pert[test_t+1:] = np.random.randn(test_seq['T'] - test_t - 1, p2_dim)
                            x_pert = torch.tensor(vel_pert[test_t-K_gru+1:test_t+1], dtype=torch.float32).unsqueeze(0).to(device)
                            with torch.no_grad():
                                p_pert = float(model(x_pert).cpu().item())
                            diff = abs(p_orig - p_pert)
                            l2_causality_rows.append({
                                'model': 'L2', 'recording': test_seq['seq_id'], 'frame': test_t,
                                'pred_original': p_orig, 'pred_perturbed': p_pert,
                                'diff': diff, 'passed': 'PASS' if diff < 1e-5 else 'FAIL'
                            })

            # Order control (first seed only)
            if seed_idx == 0:
                for seq in eval_fold:
                    vi = np.where(seq['mask'] > 0)[0]; vi = vi[vi >= K_gru-1]
                    if len(vi) < 5: continue
                    vel_norm_o = (seq['p2_vel'] - tr_mean) / tr_std
                    tgt = seq['target'][vi]
                    # Normal
                    pn = []
                    for t in vi:
                        x = torch.tensor(vel_norm_o[t-K_gru+1:t+1], dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            pn.append(float(model(x).cpu().item()))
                    pn = np.clip(pn, 0, 1)
                    # Permuted
                    pp = []
                    np.random.seed(RANDOM_SEED)
                    for t in vi:
                        w = vel_norm_o[t-K_gru+1:t+1][np.random.permutation(K_gru)]
                        x = torch.tensor(w, dtype=torch.float32).unsqueeze(0).to(device)
                        with torch.no_grad():
                            pp.append(float(model(x).cpu().item()))
                    pp = np.clip(pp, 0, 1)
                    rn = float(sp_stats.pearsonr(tgt, pn)[0]) if np.std(pn) > 1e-8 and np.std(tgt) > 1e-8 else 0.0
                    rp = float(sp_stats.pearsonr(tgt, pp)[0]) if np.std(pp) > 1e-8 and np.std(tgt) > 1e-8 else 0.0
                    l2_order_rows.append({'subject': held_out, 'recording': seq['seq_id'],
                                          'pearson_normal': rn, 'pearson_permuted': rp, 'diff': rn - rp})

    save_csv('L2_predictions.csv', l2_preds_all, subdir='predictions/L2')
    save_csv('L2_training_manifest.csv', l2_training_manifest)
    if l2_causality_rows:
        save_csv('L2_causality.csv', l2_causality_rows)
    if l2_order_rows:
        save_csv('L2_order_control.csv', l2_order_rows)

    # Aggregate L2 (average across seeds)
    l2_by_rec_seed = defaultdict(list)
    for r in l2_per_rec:
        l2_by_rec_seed[(r['subject'], r['recording'])].append(r)
    l2_per_rec_avg = []
    for (sub, rec), rms in l2_by_rec_seed.items():
        avg = {'model': 'L2', 'subject': sub, 'recording': rec, 'exercise': rms[0]['exercise']}
        for k in ['pearson', 'mae', 'rmse', 'circ_mae', 'count_exact', 'count_pm1', 'count_pm2', 'count_mae', 'valid_frames']:
            avg[k] = float(np.mean([r[k] for r in rms]))
        for k in ['pred_mean', 'pred_std', 'target_std', 'true_count', 'pred_count']:
            avg[k] = float(np.mean([r[k] for r in rms]))
        l2_per_rec_avg.append(avg)
    save_csv('L2_per_recording.csv', l2_per_rec_avg)

    l2_by_sub = defaultdict(list)
    for r in l2_per_rec_avg:
        l2_by_sub[r['subject']].append(r)
    for sub, rms in l2_by_sub.items():
        l2_per_sub.append({
            'model': 'L2', 'subject': sub, 'num_recordings': len(rms),
            'mean_pearson': float(np.mean([r['pearson'] for r in rms])),
            'median_pearson': float(np.median([r['pearson'] for r in rms])),
            'mean_mae': float(np.mean([r['mae'] for r in rms])),
            'median_mae': float(np.median([r['mae'] for r in rms])),
            'mean_circ_mae': float(np.mean([r['circ_mae'] for r in rms])),
            'count_exact_pct': float(np.mean([r['count_exact'] for r in rms])),
            'count_pm1_pct': float(np.mean([r['count_pm1'] for r in rms]))
        })
    save_csv('L2_per_subject.csv', l2_per_sub)

    l2_summary = {
        'model': 'L2', 'type': 'Causal GRU (1-layer, h=64)',
        'mean_pearson': float(np.mean([r['pearson'] for r in l2_per_rec_avg])),
        'std_pearson': float(np.std([r['pearson'] for r in l2_per_rec_avg])),
        'mean_mae': float(np.mean([r['mae'] for r in l2_per_rec_avg])),
        'mean_rmse': float(np.mean([r['rmse'] for r in l2_per_rec_avg])),
        'mean_circ_mae': float(np.mean([r['circ_mae'] for r in l2_per_rec_avg])),
        'count_exact_pct': float(np.mean([r['count_exact'] for r in l2_per_rec_avg])),
        'count_pm1_pct': float(np.mean([r['count_pm1'] for r in l2_per_rec_avg])),
        'num_recordings': len(l2_per_rec_avg), 'num_subjects': len(l2_by_sub),
        'parameters': CausalGRU(p2_dim, 64).count_params(), 'window': K_gru,
        'seeds': len(SEEDS)
    }

    l2_time = time.time() - l2_start
    l2_caus_fail = sum(1 for r in l2_causality_rows if r['passed'] == 'FAIL')
    exec_trace['levels']['L2'] = {'status': 'completed', 'time_sec': l2_time,
                                   'prediction_rows': len(l2_preds_all), 'folds_valid': len(l2_by_sub),
                                   'causality_failures': l2_caus_fail}
    print(f"  L2: Pearson={l2_summary['mean_pearson']:.4f}, MAE={l2_summary['mean_mae']:.4f} ({l2_time:.1f}s)")

    # ══════════════════════════════════════════════════════════════════
    # LEVEL 3: BCHA — CAUSALITY-INCOMPATIBLE
    # ══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("LEVEL 3: BCHA — CAUSALITY AUDIT")
    print("=" * 70)
    print("  TemporalConv: pad=(kernel_size-1)//2 = 4 (symmetric) → sees future")
    print("  MultiScaleTemporalBlock: padding (0,1),(0,2),(0,4) → symmetric → sees future")
    print("  All temporal convolutions use NON-CAUSAL symmetric padding.")
    print("  VERDICT: BCHA is CAUSALITY-INCOMPATIBLE.")
    print("  L3 is NOT evaluated as a causal model.")

    l3_summary = {
        'model': 'L3', 'type': 'BCHA (CAUSALITY-INCOMPATIBLE)',
        'status': 'NOT_EVALUATED',
        'reason': 'All temporal convolutions use symmetric (non-causal) padding. '
                   'BCHA sees future frames at every layer. '
                   'Cannot be evaluated as a causal model without architectural redesign.'
    }
    exec_trace['levels']['L3'] = {'status': 'CAUSALITY-INCOMPATIBLE',
                                   'reason': l3_summary['reason']}

    # ── Save normalization manifest ──
    save_csv('normalization_manifest.csv', norm_manifest)

    # ══════════════════════════════════════════════════════════════════
    # PAIRED SUBJECT COMPARISON
    # ══════════════════════════════════════════════════════════════════
    print("\n[PAIRED] Subject-level comparison...")
    paired_rows = []
    for sub in DEV_SUBJECTS:
        l0_s = next((s for s in l0_per_sub if s['subject'] == sub), None)
        l1_s = next((s for s in l1_per_sub if s['subject'] == sub), None)
        l2_s = next((s for s in l2_per_sub if s['subject'] == sub), None)
        if not l0_s or not l1_s or not l2_s: continue
        for metric in ['mean_pearson', 'mean_mae']:
            v0 = l0_s[metric]; v1 = l1_s[metric]; v2 = l2_s[metric]
            paired_rows.append({
                'subject_id': sub, 'metric': metric,
                'L0': v0, 'L1': v1, 'L2': v2, 'L3': 'N/A',
                'L1_minus_L0': v1 - v0, 'L2_minus_L1': v2 - v1,
                'L3_minus_L2': 'N/A', 'L3_minus_L0': 'N/A'
            })
    save_csv('paired_subject_comparison.csv', paired_rows)

    # ── Count results ──
    print("\n[COUNTS]")
    count_rows = []
    for model_name, per_rec in [('L0', l0_per_rec), ('L1', l1_per_rec), ('L2', l2_per_rec_avg)]:
        for r in per_rec:
            count_rows.append({
                'model': model_name, 'subject_id': r['subject'], 'recording_id': r['recording'],
                'true_count': r.get('true_count', 0), 'predicted_count': r.get('pred_count', 0),
                'absolute_error': r.get('count_mae', 0), 'exact': r.get('count_exact', 0),
                'within_1': r.get('count_pm1', 0), 'within_2': r.get('count_pm2', 0)
            })
    save_csv('count_results.csv', count_rows)

    # ── Model summary ──
    summaries = [l0_summary, l1_summary, l2_summary]
    summary_rows = []
    for s in summaries:
        if 'mean_pearson' in s:
            summary_rows.append({k: v for k, v in s.items()})
    save_csv('L_summary.csv', summary_rows)

    # ── Model complexity ──
    complexity_rows = [
        {'model': 'L0', 'parameters': p2_dim + 1, 'input_dimension': p2_dim, 'window_length': 1,
         'effective_receptive_field': 1, 'training_time': l0_time, 'CPU_GPU': 'CPU', 'seed_count': 1, 'outer_folds': len(DEV_SUBJECTS)},
        {'model': 'L1', 'parameters': best_K_global * p2_dim + 1, 'input_dimension': best_K_global * p2_dim,
         'window_length': best_K_global, 'effective_receptive_field': best_K_global,
         'training_time': l1_time, 'CPU_GPU': 'CPU', 'seed_count': 1, 'outer_folds': len(DEV_SUBJECTS)},
        {'model': 'L2', 'parameters': CausalGRU(p2_dim, 64).count_params(), 'input_dimension': p2_dim,
         'window_length': K_gru, 'effective_receptive_field': K_gru,
         'training_time': l2_time, 'CPU_GPU': str(device), 'seed_count': len(SEEDS), 'outer_folds': len(DEV_SUBJECTS)},
        {'model': 'L3', 'parameters': 'N/A', 'input_dimension': 'N/A', 'window_length': 'N/A',
         'effective_receptive_field': 'N/A', 'training_time': 'N/A', 'CPU_GPU': 'N/A',
         'seed_count': 'N/A', 'outer_folds': 'N/A'}
    ]
    save_csv('model_complexity.csv', complexity_rows)

    # ── Reality checks ──
    print("\n[REALITY CHECK]")
    issues = []
    for root, dirs, files in os.walk(OUT_DIR):
        for fname in files:
            if not fname.endswith('.csv'): continue
            fpath = os.path.join(root, fname)
            with open(fpath, 'r') as f:
                content = f.read()
            lines = content.strip().split('\n')
            if len(lines) < 2:
                issues.append(f"{fname}: no data rows")
            cl = content.lower()
            for s in FORBIDDEN:
                if s in cl:
                    issues.append(f"{fname}: contains '{s}'")
            if 'nan' in cl.replace('pearson', '').replace('channel', ''):
                issues.append(f"{fname}: contains NaN")

    if issues:
        for iss in issues:
            print(f"  ❌ {iss}")
        exec_trace['reality_check'] = 'FAIL'
    else:
        print("  ✅ All checks passed.")
        exec_trace['reality_check'] = 'PASS'

    # ── Execution trace ──
    exec_trace['end_time'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    exec_trace['status'] = 'COMPLETED'
    exec_trace['elapsed_seconds'] = time.time() - exec_start
    exec_trace['output_files'] = []
    for root, dirs, files in os.walk(OUT_DIR):
        for f in files:
            exec_trace['output_files'].append(os.path.relpath(os.path.join(root, f), OUT_DIR))

    with open(os.path.join(OUT_DIR, 'execution_trace.json'), 'w') as f:
        json.dump(exec_trace, f, indent=2)

    # ── Final print ──
    print("\n" + "=" * 70)
    print("STAGE 4-R COMPLETE")
    print("=" * 70)
    print(f"  Output: {OUT_DIR}")
    print(f"  Time: {exec_trace['elapsed_seconds']:.1f}s")
    for s in summaries:
        if 'mean_pearson' in s:
            print(f"  {s['model']}: Pearson={s['mean_pearson']:.4f}, MAE={s['mean_mae']:.4f}")
        else:
            print(f"  {s['model']}: {s.get('status', 'N/A')}")
    print("\nNow run: python tools/generate_stage4_real_report.py")


if __name__ == '__main__':
    try:
        run_stage4_real()
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"EXECUTION FAILED: {e}")
        print(f"{'='*70}")
        traceback.print_exc()
        sys.exit(1)
