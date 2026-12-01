import torch
import torch.nn as nn
import numpy as np

class KinematicEngine(nn.Module):
    """
    Computes 26 explicit biomechanical features from 3D joint coordinates.
    Input: [T, 17, 3] tensor of 3D poses.
    Output: [T, F] tensor of concatenated features.
    """
    def __init__(self, fps=30.0, use_rpd=False):
        super().__init__()
        self.fps = fps
        self.dt = 1.0 / fps
        self.use_rpd = use_rpd

        # Key joint indices for angles (COCO 17)
        self.angle_triplets = [
            (11, 13, 15),  # Left Knee
            (12, 14, 16),  # Right Knee
            (5, 11, 13),   # Left Hip
            (6, 12, 14),   # Right Hip
            (5, 7, 9),     # Left Elbow
            (6, 8, 10),    # Right Elbow
            (11, 5, 7),    # Left Shoulder
            (12, 6, 8)     # Right Shoulder
        ]

        # CRP Pairs (Angle 1, Angle 2)
        self.crp_pairs = [
            (0, 2),  # L Knee - L Hip
            (1, 3),  # R Knee - R Hip
            (4, 6),  # L Elbow - L Shoulder
            (5, 7)   # R Elbow - R Shoulder
        ]

        # Symmetry Pairs (Left, Right)
        self.sym_pairs = [
            (5, 6),    # Shoulders
            (7, 8),    # Elbows
            (9, 10),   # Wrists
            (11, 12),  # Hips
            (13, 14),  # Knees
            (15, 16)   # Ankles
        ]

    def _compute_angles(self, coords):
        # coords: [B, T, 17, 3]
        B, T = coords.shape[:2]
        angles = torch.zeros((B, T, len(self.angle_triplets)), device=coords.device)
        for i, (p1, p2, p3) in enumerate(self.angle_triplets):
            v1 = coords[:, :, p1, :] - coords[:, :, p2, :]
            v2 = coords[:, :, p3, :] - coords[:, :, p2, :]
            cos_theta = torch.sum(v1 * v2, dim=2) / (torch.norm(v1, dim=2) * torch.norm(v2, dim=2) + 1e-8)
            cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
            angles[:, :, i] = torch.acos(cos_theta)
        return angles

    def _compute_derivatives(self, x):
        # x is [B, T, D]
        v = torch.zeros_like(x)
        a = torch.zeros_like(x)
        j = torch.zeros_like(x)

        if x.shape[1] > 1:
            v[:, 1:] = (x[:, 1:] - x[:, :-1]) / self.dt
        if x.shape[1] > 2:
            a[:, 2:] = (v[:, 2:] - v[:, 1:-1]) / self.dt
        if x.shape[1] > 3:
            j[:, 3:] = (a[:, 3:] - a[:, 2:-1]) / self.dt
        return v, a, j

    def _compute_crp(self, angles, angular_vel):
        B, T = angles.shape[:2]
        crp = torch.zeros((B, T, len(self.crp_pairs)), device=angles.device)
        delta_r = torch.zeros((B, T, len(self.crp_pairs)), device=angles.device)
        for i, (idx1, idx2) in enumerate(self.crp_pairs):
            theta1, omega1 = angles[:, :, idx1], angular_vel[:, :, idx1]
            theta2, omega2 = angles[:, :, idx2], angular_vel[:, :, idx2]
            
            # Mean-center angles per sequence for valid phase portrait
            theta1_c = theta1 - torch.mean(theta1, dim=1, keepdim=True)
            theta2_c = theta2 - torch.mean(theta2, dim=1, keepdim=True)
            
            max_theta1 = torch.max(torch.abs(theta1_c), dim=1, keepdim=True)[0] + 1e-8
            max_omega1 = torch.max(torch.abs(omega1), dim=1, keepdim=True)[0] + 1e-8
            
            theta1_norm = theta1_c / max_theta1
            omega1_norm = omega1 / max_omega1
            phase1 = torch.atan2(omega1_norm, theta1_norm)
            r1 = torch.sqrt(theta1_norm**2 + omega1_norm**2)
            
            max_theta2 = torch.max(torch.abs(theta2_c), dim=1, keepdim=True)[0] + 1e-8
            max_omega2 = torch.max(torch.abs(omega2), dim=1, keepdim=True)[0] + 1e-8
            
            theta2_norm = theta2_c / max_theta2
            omega2_norm = omega2 / max_omega2
            phase2 = torch.atan2(omega2_norm, theta2_norm)
            r2 = torch.sqrt(theta2_norm**2 + omega2_norm**2)
            
            crp[:, :, i] = phase1 - phase2
            crp[:, :, i] = (crp[:, :, i] + torch.pi) % (2 * torch.pi) - torch.pi
            
            delta_r[:, :, i] = r1 - r2
            
        return crp, delta_r

    def _compute_symmetry(self, coords):
        B, T = coords.shape[:2]
        sym = torch.zeros((B, T, len(self.sym_pairs)), device=coords.device)
        left_hip, right_hip = coords[:, :, 11, :], coords[:, :, 12, :]
        sagittal_normal = (right_hip - left_hip)
        sagittal_normal = sagittal_normal / (torch.norm(sagittal_normal, dim=2, keepdim=True) + 1e-8)
        
        for i, (l_idx, r_idx) in enumerate(self.sym_pairs):
            l_pos, r_pos = coords[:, :, l_idx, :], coords[:, :, r_idx, :]
            l_dist = torch.abs(torch.sum((l_pos - left_hip) * sagittal_normal, dim=2))
            r_dist = torch.abs(torch.sum((r_pos - right_hip) * sagittal_normal, dim=2))
            sym[:, :, i] = torch.abs(l_dist - r_dist)
        return sym

    def forward(self, coords):
        assert coords.shape[2] == 17, f"KinematicEngine requires exact COCO-17 topology, but got {coords.shape[2]} joints. The ingestion pipeline must map NTU-25 or MMFit skeletons to COCO-17 before processing."
        
        if len(coords.shape) == 3:
            coords = coords.unsqueeze(0) # Make batch dim
            
        B, T = coords.shape[:2]
        flat_coords = coords.view(B, T, -1)
        angles = self._compute_angles(coords)
        symmetry = self._compute_symmetry(coords)
        
        velocity, accel, jerk = self._compute_derivatives(flat_coords)
        ang_vel, ang_accel, _ = self._compute_derivatives(angles)
        
        crp, delta_r = self._compute_crp(angles, ang_vel)
        
        rom = torch.max(angles, dim=1, keepdim=True)[0] - torch.min(angles, dim=1, keepdim=True)[0]
        rom_expanded = rom.expand(B, T, -1)
        
        peak_vel = torch.max(torch.abs(ang_vel), dim=1, keepdim=True)[0]
        peak_vel_expanded = peak_vel.expand(B, T, -1)
        
        mean_jerk = torch.mean(torch.abs(jerk), dim=1, keepdim=True).expand(B, T, -1)
        
        feature_list = [
            flat_coords, angles, symmetry, velocity, accel, jerk,
            ang_vel, ang_accel, crp, rom_expanded, peak_vel_expanded, mean_jerk
        ]
        
        if self.use_rpd:
            feature_list.append(delta_r)
            
        features = torch.cat(feature_list, dim=-1)
        return features

    def get_feature_dim(self):
        return 309 if self.use_rpd else 305
