#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FIT3D_ROOT="${FIT3D_ROOT:-${WORKSPACE_ROOT}/v3_extracted/fit3d}"
OUT_BASE="${OUT_BASE:-${WORKSPACE_ROOT}/outputs/antic_revision_v1}"
LOG_DIR="${OUT_BASE}/logs"
mkdir -p "${LOG_DIR}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/smoke_all_${RUN_TS}.log"

cd "${WORKSPACE_ROOT}"

{
  echo "======================================================================"
  echo "[SMOKE] ANTIC 2026 Track B1 + Track B2 + Task A4-HPC"
  echo "Workspace: ${WORKSPACE_ROOT}"
  echo "Fit3D Root: ${FIT3D_ROOT}"
  echo "Python: ${PYTHON_BIN}"
  echo "Log File: ${LOG_FILE}"
  echo "======================================================================"

  echo "[1/3] Running Track B1 Smoke Test (CPU)..."
  "${PYTHON_BIN}" run_rev_b1_baselines_hpc.py \
    --root "${WORKSPACE_ROOT}" \
    --fit3d-root "${FIT3D_ROOT}" \
    --out-dir "${OUT_BASE}/b1_baselines" \
    --smoke-test

  echo "[2/3] Running Track B2 Smoke Test (GPU/CPU)..."
  "${PYTHON_BIN}" run_rev_b2_multiseed_hpc.py \
    --root "${WORKSPACE_ROOT}" \
    --repo-root "${WORKSPACE_ROOT}" \
    --fit3d-root "${FIT3D_ROOT}" \
    --out-dir "${OUT_BASE}/b2_multiseed" \
    --smoke-test

  echo "[3/3] Running Task A4-HPC Smoke Test (GPU/CPU)..."
  "${PYTHON_BIN}" run_rev_a4_velocity_gate_hpc.py \
    --root "${WORKSPACE_ROOT}" \
    --repo-root "${WORKSPACE_ROOT}" \
    --fit3d-root "${FIT3D_ROOT}" \
    --out-dir "${OUT_BASE}/a4_velocity_gate" \
    --smoke-test

  echo "======================================================================"
  echo "[SMOKE ALL PASS] Outputs written to ${OUT_BASE}/*/_smoke_test/"
  echo "======================================================================"
} 2>&1 | tee -a "${LOG_FILE}"
