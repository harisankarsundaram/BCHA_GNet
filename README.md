# BCHA-GNet: AI-Driven Fitness Management System for Personalized Exercise Tracking

**Official code and audited benchmark release for ANTIC 2026 (Major Revision).**

This repository provides the strictly causal repetition-phase modeling, hysteresis boundary decoding, 3D skeletal velocity activity gating, exact Hungarian event-matching evaluator (`±100 ms` to `±500 ms`), and complete audited CSV results for **BCHA-GNet** on the **Fit3D** benchmark (`216` recordings across `8` subjects and `17` canonical exercises at `50.0 Hz`, `Δt = 20.0 ms/frame`).

---

## Repository Structure

```text
.
├── configs/
│   └── protocol.json                  # Locked sampling, split, feature, model & decoder contract
├── hpc_jobs/
│   ├── run_rev_smoke_all.sh           # End-to-end smoke suite for B1, B2, and A4-HPC
│   └── submit_rev_track_b_full.sbatch # Parameterized SLURM batch script for full HPC suite
├── Model/bcha_core/                   # Core ontology, kinematics, dataset, model & trainer modules
├── results/
│   ├── track_a_local/                 # Track A (A1 Ladder/Test54, A2 Calib, A3 Adaptive Hyst, A4 Phase)
│   ├── b1_baselines/                  # Track B1 (Causal Kinematic Peaks & Offline AIFit DP baselines)
│   ├── b2_multiseed/                  # Track B2 (5-seed Unified-P2, Full-8 LOSO, Wilcoxon/CIs, Latency)
│   └── a4_velocity_gate/              # Task A4-HPC (3D Velocity Energy & Causal GRU Activity Gates)
├── scratch/
│   └── run_milestone_e48_5.py         # Authoritative evaluator + 14 embedded unit tests
├── rev_hpc_common.py                  # Shared LOSO loader, Hungarian matching, bootstrap & causality audit
├── run_phase22a1_eval_hpc.py          # Canonical v_P2 representation builder & pilot evaluator
├── run_stage4_real_hpc.py             # Stage 4 causal ladder runner (L0, L1, L2)
├── run_stage5_antic2026_hpc.py        # Stage 5 suite (boundary lineage audit & Causal-MS-TCN)
├── run_rev_track_a_local.py           # Track A prediction-level evaluation suite
├── run_rev_b1_baselines_hpc.py        # Track B1 raw-pose baseline runner
├── run_rev_b2_multiseed_hpc.py        # Track B2 multi-seed, Full-8 LOSO & CPU/GPU latency benchmark
├── run_rev_a4_velocity_gate_hpc.py    # Task A4-HPC uncropped & stitched-workout activity gate runner
├── verify_release.py                  # Standalone verifier (14 unit tests + CSV & causality audits)
├── requirements.txt
└── LICENSE
```

---

## Quick Verification (No Raw Fit3D Dataset Required)

All 14 evaluator unit tests, integer event conservation laws (`matched + missed == total_gt`, `matched + spurious == total_pred`), pooled-micro identities, linear solver determinism (`max_diff == 0.0`), and all `108` future-perturbation causality audit checks across the released `results/` CSVs can be verified standalone:

```bash
pip install -r requirements.txt
python verify_release.py
```

---

## Key Audited Benchmark Results (`±300 ms` Primary Tolerance)

All values below are taken verbatim from `results/`:

### 1. Track B1 — Causal & Non-Causal Baselines vs. Learned Causal Models (`results/b1_baselines/b1_baselines_summary.csv`)

| Method | Causal | Dev6 (`N=162`) Rec-F1 | Dev6 Micro-F1 | Test54 (`N=54`) Rec-F1 | Test54 Micro-F1 | Count MAE (Dev6) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Causal_PCA1_HystPeak` | Yes | 0.2059 | 0.1982 | 0.2541 | 0.2473 | 2.006 |
| `Causal_SpeedEnergy_HystPeak` | Yes | 0.3413 | 0.3070 | 0.4726 | 0.4325 | 7.340 |
| `Causal_PCA1_ExCond_HystPeak` | Yes | 0.3374 | 0.3299 | 0.4029 | 0.4052 | 1.969 |
| `AIFit_Offline_Cropped` (`±500 ms`: `0.8040` / `0.8042`) | No | 0.5433 | 0.3535 | 0.5607 | 0.3953 | 5.698 |
| `AIFit_Offline_Uncropped` | No | 0.3544 | 0.2506 | 0.3114 | 0.2482 | 11.148 |

### 2. Track B2 — Multi-Seed Unified-$v_{P2}$, Test-54 Confirmatory & Full-8 LOSO (`results/b2_multiseed/`)

- **Matched 5-Seed Dev6 LOSO (`seeds = [42, 123, 456, 789, 2026]` on unified $v_{P2}$):**
  - `L2` (`CausalGRU`, `22,529` params, `Fixed_ConfigD`): single-seed Rec-Macro F1 **`0.7016 ± 0.0176`**, 5-seed ensemble **`0.7302`** (`Sub-Macro = 0.7264`, `Micro-F1 = 0.7266`, `Count MAE = 0.698`, `OBO = 87.0%`).
  - `L2` + `Causal_Adaptive_Hyst`: single-seed **`0.7263 ± 0.0110`**, 5-seed ensemble **`0.7680`** (`Micro-F1 = 0.7412`).
  - `L3-Causal` (`Causal-MS-TCN`, `75,009` params, `Fixed_ConfigD`): single-seed **`0.6670 ± 0.0116`**, 5-seed ensemble **`0.6967`** (`Micro-F1 = 0.6835`). With `Causal_Adaptive_Hyst`: **`0.6927 ± 0.0059`**, ensemble **`0.7445`**.
  - `L0` and `L1` deterministic ridge solvers (`b2_linear_determinism_dev6.csv`): `seed_determinism_max_diff = 0.0`.
  - Statistical tests (`b2_statistical_tests.csv`, `n=162` Dev6 recordings): `L2` wins `5/5` seeds; ensemble paired Wilcoxon vs `L1` (`p = 6.02e-21`), vs `L0` (`p = 1.00e-23`), vs `L3-Causal` (`p = 0.0767`).
- **Held-Out Test-54 Confirmatory (`b2_test54_confirmatory.csv`, `N=54`, `N_GT=222`):**
  - `L2`: single-seed mean `0.8244 ± 0.0288`, 5-seed ensemble **`0.8418`** (`Adaptive = 0.8685`).
  - `L3-Causal`: single-seed mean `0.8153 ± 0.0191`, 5-seed ensemble **`0.8578`** (`Adaptive = 0.8776`).
- **Full 8-Subject LOSO (`b2_full8_loso.csv`, `N=216`, `N_GT=899`, 3-seed `L2` ensemble):**
  - `Rec-Macro F1 = 0.8010`, `Sub-Macro F1 = 0.7935 ± 0.0609`, `Micro-F1 = 0.7925`, `Count MAE = 0.667`, `OBO = 88.0%`.
- **Causal Streaming Latency (`b2_streaming_latency_benchmark.csv`):**
  - Single-thread CPU (`EndToEnd_P2_L2StatefulO1_Decode`): **`0.162 ms/frame`** mean (`p99 = 0.237 ms`, **`6,186 FPS`** vs `20.0 ms` real-time `50 Hz` budget).

### 3. Task A4-HPC — Causal 3D Skeletal Velocity Activity Gating (`results/a4_velocity_gate/`, `±300 ms`)

- `Gate_2_CausalGRU_ActivityGate_Hyst` (`8,289` params) reduces idle false alarms and stitched-workout boundary error while preserving causality (`18/18 PASS`):
  - **Dev6 Uncropped Single (`162` recs):** `11.76 -> 4.70 FA/min` (`-60.0%`), `Rec-Macro F1: 0.6254 -> 0.6371`, `Micro-F1: 0.6237 -> 0.6477`.
  - **Dev6 Stitched Multi-Exercise (`36` workouts):** `13.35 -> 4.50 FA/min` (`-66.3%`), `Count MAE: 9.222 -> 3.722`, `Rec-Macro F1: 0.6080 -> 0.6544`.
  - **Test54 Uncropped Single (`54` recs):** `11.61 -> 4.98 FA/min` (`-57.1%`), `Rec-Macro F1: 0.7413 -> 0.7711`.
  - **Test54 Stitched Multi-Exercise (`12` workouts):** `13.12 -> 5.48 FA/min` (`-58.3%`), `Count MAE: 7.250 -> 3.333`, `Rec-Macro F1: 0.6711 -> 0.7243`.

---

## Reproducing Raw-Pose Experiments (Requires Fit3D)

1. Obtain the Fit3D dataset from its official release and extract it to `$FIT3D_ROOT` (e.g., `./v3_extracted/fit3d`, containing subject folders `fit3d_s03`, `fit3d_s04`, `fit3d_s05`, `fit3d_s07`, `fit3d_s08`, `fit3d_s09`, `fit3d_s10`, `fit3d_s11`).
2. Run the smoke test suite or individual stages:

```bash
export WORKSPACE_ROOT="$(pwd)"
export PYTHON_BIN="$(which python3)"
export FIT3D_ROOT="/path/to/fit3d"

# Smoke suite (~1-2 minutes)
bash hpc_jobs/run_rev_smoke_all.sh

# Individual full experiments
python run_rev_b1_baselines_hpc.py --root . --fit3d-root "$FIT3D_ROOT" --out-dir results/b1_baselines
python run_rev_b2_multiseed_hpc.py --root . --repo-root . --fit3d-root "$FIT3D_ROOT" --out-dir results/b2_multiseed --epochs 100
python run_rev_a4_velocity_gate_hpc.py --root . --repo-root . --fit3d-root "$FIT3D_ROOT" --out-dir results/a4_velocity_gate --epochs 20
```

To regenerate local Track A prediction-level tables after generating `L0`/`L1`/`L2` predictions (`run_stage4_real_hpc.py`) and `L3-Causal`/`Test54` predictions (`run_stage5_antic2026_hpc.py`):

```bash
python run_rev_track_a_local.py --out-dir results/track_a_local
```

> **Note:** Frame-level prediction CSV caches (`~13 MB` each) are excluded from version control to keep the repository lightweight; aggregated audited CSVs and manifests under `results/` are tracked in full.

---

## License & Citation

Code is released under the **MIT License** (see [LICENSE](LICENSE)). The Fit3D dataset remains subject to its original license and terms of use.
