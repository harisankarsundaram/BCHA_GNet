#!/usr/bin/env bash
#SBATCH --job-name=bcha_antic_rev
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/antic_revision_v1/logs/rev_track_b_%j.out
#SBATCH --error=outputs/antic_revision_v1/logs/rev_track_b_%j.err

set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FIT3D_ROOT="${FIT3D_ROOT:-${WORKSPACE_ROOT}/v3_extracted/fit3d}"
OUT_BASE="${OUT_BASE:-${WORKSPACE_ROOT}/outputs/antic_revision_v1}"

mkdir -p "${OUT_BASE}/logs"
cd "${WORKSPACE_ROOT}"

echo "======================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local} | Start: $(date -Iseconds)"
echo "Workspace: ${WORKSPACE_ROOT} | Fit3D Root: ${FIT3D_ROOT}"
nvidia-smi || true
echo "======================================================================"

echo "[1/3] Running Track B1 Full Run (Causal Kinematic Baselines + AIFit Offline)..."
"${PYTHON_BIN}" run_rev_b1_baselines_hpc.py \
  --root "${WORKSPACE_ROOT}" \
  --fit3d-root "${FIT3D_ROOT}" \
  --out-dir "${OUT_BASE}/b1_baselines"

echo "[2/3] Running Track B2 Full Run (5-Seed Unified-P2 + Full8 LOSO + Latency)..."
"${PYTHON_BIN}" run_rev_b2_multiseed_hpc.py \
  --root "${WORKSPACE_ROOT}" \
  --repo-root "${WORKSPACE_ROOT}" \
  --fit3d-root "${FIT3D_ROOT}" \
  --out-dir "${OUT_BASE}/b2_multiseed" \
  --epochs 100

echo "[3/3] Running Task A4-HPC Full Run (Velocity Activity Gates + Stitched Workouts)..."
"${PYTHON_BIN}" run_rev_a4_velocity_gate_hpc.py \
  --root "${WORKSPACE_ROOT}" \
  --repo-root "${WORKSPACE_ROOT}" \
  --fit3d-root "${FIT3D_ROOT}" \
  --out-dir "${OUT_BASE}/a4_velocity_gate" \
  --epochs 20

echo "======================================================================"
echo "ALL TRACK B + A4 FULL EXPERIMENTS COMPLETE | End: $(date -Iseconds)"
echo "======================================================================"
