import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import pandas as pd

from bcha_core.config import Config
from bcha_core.ontology import CLASS_TO_IDX, get_canonical_class, FIT3D_TO_COCO_MAP, NTU_TO_COCO_MAP, MMFIT_TO_COCO_MAP

def build_fit3d_rep_phase_target(num_frames, boundaries, joints=None, target_type='linear'):
    """
    Constructs the repetition phase array and a mask array.
    target_type options: 
      - 'linear': Phase advances linearly in time.
      - 'kinematic': Phase advances proportional to global kinematic progress.
      - 'adaptive_kinematic': Phase advances proportional to sequence-adaptive velocity-energy (B4-B2).
    """
    phase_array = np.zeros(num_frames, dtype=np.float32)
    mask_array = np.zeros(num_frames, dtype=np.float32)
    if not boundaries or len(boundaries) < 2:
        return phase_array, mask_array
        
    # Pre-calculate velocity for kinematic types
    v_kin = np.zeros(num_frames, dtype=np.float32)
    if (target_type == 'kinematic' or target_type == 'adaptive_kinematic') and joints is not None:
        if target_type == 'adaptive_kinematic':
            # 1. Calculate per-joint Velocity-Energy over the whole sequence
            E_j = np.zeros(joints.shape[1], dtype=np.float32)
            for t in range(1, num_frames):
                diff = joints[t] - joints[t-1]
                E_j += np.sum(diff**2, axis=1)
            w_j = E_j / (np.sum(E_j) + 1e-8)
            
            # 2. Calculate weighted velocity
            for t in range(1, num_frames):
                diff = joints[t] - joints[t-1]
                sq_dist = np.sum(diff**2, axis=1)
                v_kin[t] = np.sqrt(np.sum(w_j * sq_dist))
        else:
            for t in range(1, num_frames):
                diff = joints[t] - joints[t-1]
                v_kin[t] = np.sqrt(np.sum(diff**2))

    for i in range(len(boundaries) - 1):
        b_start = int(boundaries[i])
        b_end = int(boundaries[i+1])
        
        # Valid bounds check
        if b_start >= b_end or b_start >= num_frames:
            continue
        b_end = min(b_end, num_frames)
        
        length = b_end - b_start
        
        if target_type == 'linear' or joints is None:
            for t in range(b_start, b_end):
                phase_array[t] = (t - b_start) / float(length)
                mask_array[t] = 1.0
        else:
            rep_v = v_kin[b_start:b_end]
            cum_v = np.cumsum(rep_v)
            total_v = cum_v[-1] if cum_v[-1] > 1e-6 else 1.0
            
            if total_v < 1e-4:
                for t in range(b_start, b_end):
                    phase_array[t] = (t - b_start) / float(length)
                    mask_array[t] = 1.0
            else:
                for t in range(b_start, b_end):
                    phase_array[t] = cum_v[t - b_start] / total_v
                    mask_array[t] = 1.0
            
    return phase_array, mask_array

def build_mmfit_exertion_target(segment_start_sec, segment_end_sec, hr_timestamps, hr_values):
    if len(hr_timestamps) == 0 or len(hr_values) == 0:
        return 0.0, 0.0
        
    session_start = hr_timestamps[0]
    baseline_mask = (hr_timestamps >= session_start) & (hr_timestamps <= session_start + 60.0)
    
    if not np.any(baseline_mask):
        return 0.0, 0.0
    hr_base = np.mean(hr_values[baseline_mask])
    hr_ref = np.percentile(hr_values, 95)
    
    if hr_ref <= hr_base + 1e-5:
        return 0.0, 0.0
        
    segment_mask = (hr_timestamps >= segment_start_sec) & (hr_timestamps <= segment_end_sec)
    
    if not np.any(segment_mask):
        return 0.0, 0.0
        
    segment_avg_hr = np.mean(hr_values[segment_mask])
    exertion = (segment_avg_hr - hr_base) / (hr_ref - hr_base)
    exertion = np.clip(exertion, 0.0, 1.0)
    
    return float(exertion), 1.0



class FitnessUnifiedDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list
        self.T_target = Config.SEQ_LEN
        self.stride = Config.STRIDE

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        poses_3d_raw = item['poses_3d']
        T_orig = poses_3d_raw.shape[0]
        
        # --- Classification Contract: Global Temporal Sampling ---
        if T_orig == 0:
            cls_poses = np.zeros((self.T_target, 17, 3), dtype=np.float32)
        elif T_orig == 1:
            cls_poses = np.tile(poses_3d_raw[0], (self.T_target, 1, 1))
        else:
            t_idx = np.round(np.linspace(0, T_orig - 1, self.T_target)).astype(int)
            cls_poses = poses_3d_raw[t_idx]
            
        cls_poses = torch.tensor(cls_poses, dtype=torch.float32)
        ex_label = torch.tensor(item['exercise_class'], dtype=torch.long)
        
        # Extract full sequence targets for repetition
        if item.get('rep_phase') is not None:
            rep_target_full = torch.tensor(item['rep_phase'], dtype=torch.float32)
            rep_mask_full = torch.tensor(item['rep_mask'], dtype=torch.float32)
        else:
            rep_target_full = torch.zeros(T_orig, dtype=torch.float32)
            rep_mask_full = torch.zeros(T_orig, dtype=torch.float32)
            
        # Generate overlapping windows
        rep_windows = []
        rep_targets_windows = []
        rep_masks_windows = []
        
        if T_orig <= self.T_target:
            window = np.zeros((self.T_target, 17, 3), dtype=np.float32)
            window[:T_orig] = poses_3d_raw
            rep_windows.append(window)
            
            w_tgt = torch.zeros(self.T_target, dtype=torch.float32)
            w_tgt[:T_orig] = rep_target_full
            rep_targets_windows.append(w_tgt)
            
            w_msk = torch.zeros(self.T_target, dtype=torch.float32)
            w_msk[:T_orig] = rep_mask_full
            rep_masks_windows.append(w_msk)
            
        else:
            start_idx = 0
            while start_idx + self.T_target <= T_orig:
                rep_windows.append(poses_3d_raw[start_idx : start_idx + self.T_target])
                rep_targets_windows.append(rep_target_full[start_idx : start_idx + self.T_target])
                rep_masks_windows.append(rep_mask_full[start_idx : start_idx + self.T_target])
                start_idx += self.stride
            
            # Boundary Guarantee: Ensure the final frame is covered
            # start_idx is currently at the next *potential* start that exceeded T_orig.
            # The last window we pushed started at (start_idx - self.stride).
            last_end = (start_idx - self.stride) + self.T_target
            if last_end < T_orig:
                final_start = max(0, T_orig - self.T_target)
                rep_windows.append(poses_3d_raw[final_start : final_start + self.T_target])
                rep_targets_windows.append(rep_target_full[final_start : final_start + self.T_target])
                rep_masks_windows.append(rep_mask_full[final_start : final_start + self.T_target])
                
        rep_windows = torch.tensor(np.stack(rep_windows), dtype=torch.float32) # [num_windows, SEQ_LEN, 17, 3]
        rep_targets_windows = torch.stack(rep_targets_windows, dim=0) # [num_windows, SEQ_LEN]
        rep_masks_windows = torch.stack(rep_masks_windows, dim=0) # [num_windows, SEQ_LEN]
            
        # Default placeholder targets for QLT / EXE
        qlt_target = torch.tensor(0.0, dtype=torch.float32)
        qlt_mask = torch.tensor(0.0, dtype=torch.float32)
        
        exe_target = torch.tensor(0.0, dtype=torch.float32)
        exe_mask = torch.tensor(0.0, dtype=torch.float32)
        
        if item['source'] == 'mmfit' and item.get('exe_mask') == 1.0:
            exe_target = torch.tensor(item['exe_target'], dtype=torch.float32)
            exe_mask = torch.tensor(1.0, dtype=torch.float32)

        return {
            'cls_poses': cls_poses,            # [SEQ_LEN, 17, 3]
            'rep_windows': rep_windows,        # [num_windows, SEQ_LEN, 17, 3]
            'rep_targets_windows': rep_targets_windows,
            'rep_masks_windows': rep_masks_windows,
            'num_windows': rep_windows.shape[0],
            'T_orig': T_orig,
            'ex_label': ex_label,
            'rep_target_full': rep_target_full, # [T_orig]
            'rep_mask_full': rep_mask_full,     # [T_orig]
            'qlt_target': qlt_target, 'qlt_mask': qlt_mask,
            'exe_target': exe_target, 'exe_mask': exe_mask,
            'source': item['source'],
            'subject_id': item.get('subject_id', 'unknown')
        }

def unified_collate_fn(batch):
    cls_poses = torch.stack([item['cls_poses'] for item in batch], dim=0) # [B, SEQ_LEN, 17, 3]
    ex_labels = torch.stack([item['ex_label'] for item in batch], dim=0)
    
    # We pack rep_windows sequentially, keeping track of which window belongs to which batch item
    all_rep_windows = []
    all_rep_targets_windows = []
    all_rep_masks_windows = []
    seq_indices = []
    
    for i, item in enumerate(batch):
        all_rep_windows.append(item['rep_windows'])
        all_rep_targets_windows.append(item['rep_targets_windows'])
        all_rep_masks_windows.append(item['rep_masks_windows'])
        seq_indices.extend([i] * item['num_windows'])
        
    rep_windows_flat = torch.cat(all_rep_windows, dim=0) # [sum(num_windows), SEQ_LEN, 17, 3]
    rep_targets_windows_flat = torch.cat(all_rep_targets_windows, dim=0) # [sum(num_windows), SEQ_LEN]
    rep_masks_windows_flat = torch.cat(all_rep_masks_windows, dim=0) # [sum(num_windows), SEQ_LEN]
    seq_indices = torch.tensor(seq_indices, dtype=torch.long)
    
    # We don't stack rep_target_full directly since it's variable length. We keep it as a list.
    rep_targets_list = [item['rep_target_full'] for item in batch]
    rep_masks_list = [item['rep_mask_full'] for item in batch]
    T_orig_list = [item['T_orig'] for item in batch]
    
    qlt_target = torch.stack([item['qlt_target'] for item in batch], dim=0)
    qlt_mask = torch.stack([item['qlt_mask'] for item in batch], dim=0)
    exe_target = torch.stack([item['exe_target'] for item in batch], dim=0)
    exe_mask = torch.stack([item['exe_mask'] for item in batch], dim=0)
    
    return {
        'cls_poses': cls_poses,
        'ex_label': ex_labels,
        
        # Repetition inputs
        'rep_windows': rep_windows_flat,
        'rep_target': rep_targets_windows_flat, # For trainer.py directly
        'rep_mask': rep_masks_windows_flat,     # For trainer.py directly
        'seq_indices': seq_indices,
        'rep_targets_list': rep_targets_list,
        'rep_masks_list': rep_masks_list,
        'T_orig_list': T_orig_list,
        'subject_id_list': [item['subject_id'] for item in batch],
        'seq_id_list': [item.get('seq_id', f"seq_{i}") for i, item in enumerate(batch)],
        'source_list': [item['source'] for item in batch],
        
        # Additional task targets
        'qlt_target': qlt_target,
        'qlt_mask': qlt_mask,
        'exe_target': exe_target,
        'exe_mask': exe_mask
    }

class Fit3DExtractor:
    def __init__(self, extract_dir, phase_target_type='linear'):
        self.extract_dir = extract_dir
        self.phase_target_type = phase_target_type
        
    def process(self):
        print("Extracting Fit3D Data...")
        sequences = []
        if not os.path.exists(self.extract_dir):
            return sequences
            
        for root, dirs, files in os.walk(self.extract_dir):
            if 'rep_ann.json' in files:
                rep_ann_path = os.path.join(root, 'rep_ann.json')
                joints_dir = os.path.join(root, 'joints3d_25')
                if not os.path.isdir(joints_dir): continue
                
                with open(rep_ann_path, 'r') as f:
                    rep_ann = json.load(f)
                
                for exercise_name, boundaries in rep_ann.items():
                    canonical = get_canonical_class(exercise_name)
                    if canonical == 'warmup': continue
                    
                    joints_path = os.path.join(joints_dir, f'{exercise_name}.json')
                    if not os.path.exists(joints_path): continue
                    
                    with open(joints_path, 'r') as f:
                        data = json.load(f)
                    
                    joints_raw = np.array(data['joints3d_25'], dtype=np.float32)
                    joints_coco = joints_raw[:, FIT3D_TO_COCO_MAP, :]
                    
                    num_frames = joints_coco.shape[0]
                    # Generate scientific target
                    phase_array, mask_array = build_fit3d_rep_phase_target(
                        num_frames, boundaries, joints=joints_coco, target_type=self.phase_target_type)
                            
                    # Extract subject_id from the root folder name (e.g. 's01')
                    subject_id = f"fit3d_{os.path.basename(root)}"
                    
                    sequences.append({
                        'source': 'fit3d',
                        'subject_id': subject_id,
                        'poses_3d': joints_coco,
                        'exercise_class': CLASS_TO_IDX[canonical],
                        'rep_phase': phase_array,
                        'rep_mask': mask_array
                    })
        return sequences

class NTUExtractor:
    def __init__(self, extract_dir):
        self.extract_dir = extract_dir
        
    def process(self):
        print("Extracting NTU RGB+D Data...")
        sequences = []
        if not os.path.exists(self.extract_dir):
            return sequences
        # Not fully implemented for HPC logic safety, but in full parsing we extract subject from filename:
        # e.g., 'S029C002P048R001A081' -> P048 is the subject.
        return sequences

class MMFitExtractor:
    def __init__(self, extract_dir):
        self.extract_dir = extract_dir
        
    def process(self):
        print("Extracting MMFit Data...")
        sequences = []
        if not os.path.exists(self.extract_dir):
            return sequences
            
        for root, dirs, files in os.walk(self.extract_dir):
            label_files = [f for f in files if f.endswith('_labels.csv')]
            for lf in label_files:
                workout_id = lf.replace('_labels.csv', '')
                pose_path = os.path.join(root, f'{workout_id}_pose_3d.npy')
                if not os.path.exists(pose_path): continue
                
                hr_path = os.path.join(root, f'{workout_id}_sw_l_hr.npy')
                hr_available = False
                hr_time = []
                hr_vals = []
                if os.path.exists(hr_path):
                    hr_data = np.load(hr_path)
                    if len(hr_data) > 0 and hr_data.shape[1] >= 3:
                        # Assuming index 1 is Unix timestamp in ms, index 2 is HR
                        hr_time = hr_data[:, 1] / 1000.0 # Convert to seconds
                        hr_vals = hr_data[:, 2]
                        hr_available = True
                
                pose_raw = np.load(pose_path)
                pose_3d = pose_raw.transpose(1, 2, 0).astype(np.float32)
                total_frames = pose_3d.shape[0]
                
                labels_df = pd.read_csv(
                    os.path.join(root, lf), header=None,
                    names=['start_frame', 'end_frame', 'rep_count', 'exercise'],
                    skipinitialspace=True
                )
                
                # We assume video is 30 FPS for now if MMFit lacks video timestamps. 
                # (A deeper implementation would parse video metadata).
                FPS = 30.0
                # We assume video start time is roughly matched to sensor start time if not explicitly provided.
                # In real MMFit, the timestamps in _sw_l_hr.npy can be matched to video start.
                # Let's align assuming frame 0 = hr_time[0].
                session_start_sec = hr_time[0] if hr_available else 0.0
                
                for _, row in labels_df.iterrows():
                    start, end = int(row['start_frame']), int(row['end_frame'])
                    canonical = get_canonical_class(str(row['exercise']).strip())
                    if canonical == 'warmup': continue
                    if end > total_frames: end = total_frames
                    if start >= end: continue
                    
                    segment_joints = pose_3d[start:end]
                    joints_coco = segment_joints[:, MMFIT_TO_COCO_MAP, :]
                    
                    exe_target = 0.0
                    exe_mask = 0.0
                    
                    if hr_available:
                        seg_start_sec = session_start_sec + (start / FPS)
                        seg_end_sec = session_start_sec + (end / FPS)
                        exe_target, exe_mask = build_mmfit_exertion_target(seg_start_sec, seg_end_sec, hr_time, hr_vals)
                    
                    subject_id = f"mmfit_{workout_id}"
                    
                    sequences.append({
                        'source': 'mmfit',
                        'subject_id': subject_id,
                        'poses_3d': joints_coco,
                        'exercise_class': CLASS_TO_IDX[canonical],
                        'exe_target': exe_target,
                        'exe_mask': exe_mask
                    })
        return sequences

def create_unified_dataloaders(multi_window=False, phase_target_type='linear'):
    all_data = []
    
    fit3d = Fit3DExtractor(os.path.join(Config.EXTRACT_DIR, 'fit3d'), phase_target_type=phase_target_type).process()
    all_data.extend(fit3d)
    
    mmfit = MMFitExtractor(os.path.join(Config.EXTRACT_DIR, 'mmfit')).process()
    all_data.extend(mmfit)
    
    ntu = NTUExtractor(os.path.join(Config.EXTRACT_DIR, 'ntu')).process()
    all_data.extend(ntu)
    
    if len(all_data) == 0:
        raise RuntimeError(f"REAL DATA MISSING: No data found in extract_dir ({Config.EXTRACT_DIR}). Execution on HPC required. Dummy data injection is STRICTLY FORBIDDEN.")
    
    # === V2-A: Global Class-Aware Subject Splitting ===
    import random
    from bcha_core.ontology import NUM_CLASSES
    
    subject_classes = {}
    for d in all_data:
        sub = d['subject_id']
        cls = int(d['exercise_class'])
        if sub not in subject_classes:
            subject_classes[sub] = set()
        subject_classes[sub].add(cls)
        
    class_subject_counts = {c: 0 for c in range(NUM_CLASSES)}
    for sub, classes in subject_classes.items():
        for c in classes:
            class_subject_counts[c] += 1
            
    subject_rarity = {}
    for sub, classes in subject_classes.items():
        if len(classes) == 0:
            subject_rarity[sub] = 0
            continue
        min_freq = min([class_subject_counts[c] for c in classes])
        subject_rarity[sub] = 1.0 / min_freq
        
    sorted_subjects = sorted(subject_classes.keys(), key=lambda s: (subject_rarity[s], s), reverse=True)
    
    target_ratios = {'train': 0.70, 'val': 0.15, 'test': 0.15}
    split_assignments = {'train': set(), 'val': set(), 'test': set()}
    
    split_class_counts = {s: {c: 0 for c in range(NUM_CLASSES)} for s in ['train', 'val', 'test']}
    split_total_seqs = {'train': 0, 'val': 0, 'test': 0}
    
    subject_seq_count = {}
    for d in all_data:
        sub = d['subject_id']
        subject_seq_count[sub] = subject_seq_count.get(sub, 0) + 1
        
    total_seqs = max(1, len(all_data))
    
    for sub in sorted_subjects:
        classes_provided = subject_classes[sub]
        seq_count = subject_seq_count[sub]
        
        best_split = None
        best_score = -999999
        
        for s in ['train', 'val', 'test']:
            score = 0
            for c in classes_provided:
                if split_class_counts[s][c] == 0:
                    score += 10000
                elif split_class_counts[s][c] < 2:
                    score += 1000
                    
            current_ratio = (split_total_seqs[s] + seq_count) / total_seqs
            ratio_diff = target_ratios[s] - current_ratio
            score += ratio_diff * 100
            
            if score > best_score:
                best_score = score
                best_split = s
                
        split_assignments[best_split].add(sub)
        split_total_seqs[best_split] += seq_count
        for c in classes_provided:
            split_class_counts[best_split][c] += 1
            
    train_subjects = split_assignments['train']
    val_subjects = split_assignments['val']
    test_subjects = split_assignments['test']
    
    # Filter sequences by subject
    train_data = [d for d in all_data if d['subject_id'] in train_subjects]
    val_data = [d for d in all_data if d['subject_id'] in val_subjects]
    test_data = [d for d in all_data if d['subject_id'] in test_subjects]
    
    print("\n========== GLOBAL CLASS-AWARE SPLIT INFO ==========")
    print(f"Unique subjects -> Train: {len(train_subjects)}, Val: {len(val_subjects)}, Test: {len(test_subjects)}")
    
    overlap_tv = len(train_subjects.intersection(val_subjects))
    overlap_tt = len(train_subjects.intersection(test_subjects))
    overlap_vt = len(val_subjects.intersection(test_subjects))
    print(f"Subject overlap -> Train-Val: {overlap_tv}, Train-Test: {overlap_tt}, Val-Test: {overlap_vt}")
    
    print("\nClass distribution (sequences):")
    print(f"{'Class'.ljust(25)} {'Train'.rjust(6)} {'Val'.rjust(5)} {'Test'.rjust(5)}")
    
    from bcha_core.ontology import IDX_TO_CLASS
    for c in range(NUM_CLASSES):
        name = IDX_TO_CLASS.get(c, str(c))
        if name == 'warmup': continue
        
        t_c = sum(1 for d in train_data if int(d['exercise_class']) == c)
        v_c = sum(1 for d in val_data if int(d['exercise_class']) == c)
        e_c = sum(1 for d in test_data if int(d['exercise_class']) == c)
        if t_c + v_c + e_c > 0:
            print(f"{name.ljust(25)} {str(t_c).rjust(6)} {str(v_c).rjust(5)} {str(e_c).rjust(5)}")
            
    print(f"\nSubject Disjoint Split - Train: {len(train_data)} seqs, Val: {len(val_data)} seqs, Test: {len(test_data)} seqs\n")

    train_dataset = FitnessUnifiedDataset(train_data)
    val_dataset = FitnessUnifiedDataset(val_data)
    test_dataset = FitnessUnifiedDataset(test_data)
    collate = unified_collate_fn
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, drop_last=True, collate_fn=collate) if len(train_dataset) >= Config.BATCH_SIZE else []
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=collate) if len(val_dataset) > 0 else []
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=collate) if len(test_dataset) > 0 else []

    return train_loader, val_loader, test_loader
