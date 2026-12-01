#!/usr/bin/env python3
"""
Standalone Release Verification Suite for BCHA-GNet (ANTIC 2026)
=================================================================
Runs without requiring raw Fit3D data:
  1. Executes all 14 embedded evaluator unit tests via AST extraction from
     `scratch/run_milestone_e48_5.py` (causal trailing SMA delay/invariance,
     Hungarian bipartite optimality, tie-breaking, boundary extraction, and
     aggregation identities).
  2. Audits all CSV artifacts in `results/` for NaN/Inf invariants, integer
     event conservation laws (`matched + missed == total_gt`,
     `matched + spurious == total_pred`), pooled-micro P/R/F1 identities,
     100% pass across all future-perturbation causality checks, and exact
     deterministic linear solver invariance (`max_diff == 0.0`).
"""

import ast
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REPO_ROOT = os.path.abspath(os.path.dirname(__file__))

EVALUATOR_NAMES = {
    "causal_trailing_sma",
    "decode_historical",
    "decode_dual_threshold",
    "extract_ground_truth_boundaries",
    "match_events_hungarian",
    "run_evaluator_unit_tests",
}


def load_evaluator_and_tests() -> dict:
    src_path = os.path.join(REPO_ROOT, "scratch", "run_milestone_e48_5.py")
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Missing authoritative evaluator source: {src_path}")
    with open(src_path, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source, filename=src_path)
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in EVALUATOR_NAMES
    ]
    found = {n.name for n in selected}
    missing = EVALUATOR_NAMES - found
    if missing:
        raise RuntimeError(f"Missing expected evaluator functions: {sorted(missing)}")

    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {
        "np": np,
        "linear_sum_assignment": linear_sum_assignment,
        "FIT3D_FPS": 50.0,
        "FRAME_PERIOD_MS": 20.0,
    }
    exec(compile(mod, src_path, "exec"), ns)
    return ns


def audit_csv_invariants(results_root: str) -> tuple[int, int, int]:
    csv_paths = sorted(glob.glob(os.path.join(results_root, "**", "*.csv"), recursive=True))
    if not csv_paths:
        raise RuntimeError(f"No CSV files found under {results_root}")

    conservation_rows = 0
    causality_checks = 0

    for path in csv_paths:
        rel = os.path.relpath(path, results_root).replace("\\", "/")
        df = pd.read_csv(path)
        assert len(df) > 0, f"Empty CSV: {rel}"

        # 1. Check Inf across all numeric columns
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            arr = df[col].to_numpy(dtype=np.float64)
            assert not np.isinf(arr).any(), f"Inf detected in {rel}:{col}"

        # 2. Validate NaN discipline (strictly disallowed outside documented conditional columns)
        nan_counts = df.isna().sum()
        for col, cnt in nan_counts[nan_counts > 0].items():
            if col.startswith("matched_timing_"):
                if "matched_events" in df.columns:
                    bad = df[df[col].isna() & (df["matched_events"] > 0)]
                elif "matched" in df.columns:
                    bad = df[df[col].isna() & (df["matched"] > 0)]
                elif "test_matched" in df.columns:
                    bad = df[df[col].isna() & (df["test_matched"] > 0)]
                else:
                    bad = df[df[col].isna()]
                assert len(bad) == 0, f"Unexpected NaN with >0 matches in {rel}:{col}"
            elif col in {"frozen_dev_tau_high", "frozen_dev_tau_low"} and "variant" in df.columns:
                bad = df[df[col].isna() & (df["variant"] == "Exercise_Conditioned_LOSO")]
                assert len(bad) == 0, f"Unexpected NaN on Exercise_Conditioned_LOSO rows in {rel}:{col}"
            else:
                raise AssertionError(f"Unexpected {cnt} NaN values in {rel}:{col}")

        # 3. Check standard count conservation and micro P/R/F1 laws
        triples = [
            ("total_gt_events", "total_pred_events", "matched_events", "missed_events", "spurious_events",
             "pooled_micro_precision", "pooled_micro_recall", "pooled_micro_f1"),
            ("ensemble_total_gt_events", "ensemble_total_pred_events", "ensemble_matched_events",
             "ensemble_missed_events", "ensemble_spurious_events",
             "ensemble_pooled_micro_precision", "ensemble_pooled_micro_recall", "ensemble_pooled_micro_f1"),
        ]
        for gt_c, pr_c, m_c, ms_c, sp_c, p_c, r_c, f1_c in triples:
            if {gt_c, pr_c, m_c, ms_c, sp_c}.issubset(df.columns):
                assert (df[m_c] + df[ms_c] == df[gt_c]).all(), f"GT conservation failed in {rel}"
                assert (df[m_c] + df[sp_c] == df[pr_c]).all(), f"Pred conservation failed in {rel}"
                conservation_rows += len(df)
                if {p_c, r_c, f1_c}.issubset(df.columns):
                    for _, row in df.iterrows():
                        exp_p = row[m_c] / row[pr_c] if row[pr_c] > 0 else 1.0
                        exp_r = row[m_c] / row[gt_c] if row[gt_c] > 0 else 1.0
                        exp_f1 = (2 * row[m_c] / (row[gt_c] + row[pr_c])) if (row[gt_c] + row[pr_c]) > 0 else 1.0
                        assert abs(row[p_c] - exp_p) < 1e-6, f"Micro-P mismatch in {rel}"
                        assert abs(row[r_c] - exp_r) < 1e-6, f"Micro-R mismatch in {rel}"
                        assert abs(row[f1_c] - exp_f1) < 1e-6, f"Micro-F1 mismatch in {rel}"

        # Per-recording matched/missed/spurious conservation
        if {"gt_events", "pred_events", "matched", "missed", "spurious"}.issubset(df.columns):
            assert (df["matched"] + df["missed"] == df["gt_events"]).all(), f"Per-rec GT conservation failed in {rel}"
            assert (df["matched"] + df["spurious"] == df["pred_events"]).all(), f"Per-rec Pred conservation failed in {rel}"
            conservation_rows += len(df)

        # Idle + active spurious identity in gated experiments
        if {"idle_spurious", "active_spurious", "spurious_events"}.issubset(df.columns):
            assert (df["idle_spurious"] + df["active_spurious"] == df["spurious_events"]).all(), (
                f"Idle+Active spurious conservation failed in {rel}"
            )

        # 4. Causality audit checks
        if "causality_audit" in rel:
            if "passed" in df.columns:
                vals = df["passed"].astype(str).str.upper()
                assert vals.isin(["PASS", "TRUE"]).all(), f"Causality check failed in {rel}"
            elif "status" in df.columns:
                vals = df["status"].astype(str).str.upper()
                assert (vals == "PASS").all(), f"Causality status failed in {rel}"
            else:
                raise AssertionError(f"Unrecognized causality audit schema in {rel}")
            if "max_abs_diff" in df.columns:
                assert (df["max_abs_diff"].to_numpy(dtype=np.float64) < 1e-6).all(), (
                    f"Future-perturbation leakage >= 1e-6 in {rel}"
                )
            causality_checks += len(df)

        # 5. Linear determinism check
        if rel.endswith("b2_linear_determinism_dev6.csv"):
            assert (df["seed_determinism_max_diff"].to_numpy(dtype=np.float64) == 0.0).all(), (
                f"Non-zero linear determinism diff in {rel}"
            )

    return len(csv_paths), conservation_rows, causality_checks


def main() -> int:
    print("=" * 70)
    print("BCHA-GNet (ANTIC 2026) Standalone Release Verification")
    print("=" * 70)

    print("\n[1/2] Running Authoritative Evaluator Unit Tests (14 tests)...")
    ns = load_evaluator_and_tests()
    ns["run_evaluator_unit_tests"]()

    print("\n[2/2] Auditing Released CSV Results & Causality Logs...")
    results_root = os.path.join(REPO_ROOT, "results")
    n_csvs, n_cons, n_caus = audit_csv_invariants(results_root)
    print(f"  CSVs audited:              {n_csvs}")
    print(f"  Conservation rows checked: {n_cons}")
    print(f"  Causality checks verified: {n_caus} / {n_caus} PASS (max_abs_diff < 1e-6)")
    print("  Linear determinism:        L0/L1 seed_determinism_max_diff == 0.0")
    print("\n[VERIFICATION PASSED] All unit tests, conservation laws, and causality audits passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
