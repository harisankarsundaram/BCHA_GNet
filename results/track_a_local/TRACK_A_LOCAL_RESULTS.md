# TRACK A (LOCAL PREDICTION-ONLY SUITE) — VERIFIED RESULTS REPORT

**Execution Script:** `run_rev_track_a_local.py` (Runtime: `371.4s`, `--smoke-test` verified prior to full run)  
**Output Directory:** `outputs/antic_revision_v1/track_a_local/`  
**Manifest:** `outputs/antic_revision_v1/track_a_local/manifest.json` (`git_commit = 38053e490ee6efae096f4399cb0ab3c42c21c5da`)  
**Authoritative Evaluator:** `scratch/run_milestone_e48_5.py` (`causal_trailing_sma`, `decode_historical`, `decode_dual_threshold`, `extract_ground_truth_boundaries`, `match_events_hungarian`)  

---

## 0. Parity Verification & Causality Audits

| Audit Check | Target / Expectation | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Config D Parity (Dev6 @ ±300 ms)** | `0.6966` | `0.696563` (`matched=503, missed=174, spurious=289`) | **PASS** |
| **Config D Parity (Test54 @ ±300 ms)** | `0.8547` | `0.854724` (`matched=193, missed=29, spurious=43`) | **PASS** |
| **Task A3 Future-Perturbation Audit** | `max_abs_diff == 0.0` (18 checks) | `18 / 18 PASS` (`max_abs_diff = 0.0`) | **PASS** |
| **Task A4 Future-Perturbation Audit** | `max_abs_diff == 0.0` (18 checks) | `18 / 18 PASS` (`max_abs_diff = 0.0`) | **PASS** |
| **Count & Metric Conservation Laws** | All rows across 13 CSVs | `matched + missed == total_gt`, `matched + spurious == total_pred` | **PASS** |

---

## 1. TASK A1 — Dev Ladder & Held-Out Test-54 (`fit3d_s05` vs `fit3d_s09`) Breakdown

### a) Dev6 Causal Ladder (`N_rec = 162`, `N_GT = 677`, `±300 ms`) — `a1_ladder_dev_full_metrics.csv`

| Model | Decoder | Pearson $r$ | Circ MAE | Rec-Macro F1 | Sub-Macro F1 (Mean±Std) | Pooled Micro-F1 | Count MAE | OBO Acc | Timing MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0` | `Config_E_Single5` | 0.4699 | 0.2045 | 0.5042 | 0.3773±0.0514 | 0.3726 | 10.593 | 17.9% | 107.4 ms |
| `L0` | `Config_D_Dual5` | 0.4699 | 0.2045 | 0.1458 | 0.1860±0.0479 | 0.1866 | 2.321 | 43.8% | 173.4 ms |
| `L1` | `Config_E_Single5` | 0.5493 | 0.1852 | 0.5944 | 0.4615±0.0665 | 0.4584 | 6.401 | 42.0% | 128.9 ms |
| `L1` | `Config_D_Dual5` | 0.5493 | 0.1852 | 0.2517 | 0.2870±0.0859 | 0.2892 | 1.759 | 61.1% | 181.6 ms |
| `L2` | `Config_E_Single5` | 0.6672 | 0.1387 | 0.6586 | 0.5430±0.0553 | 0.5389 | 4.747 | 46.9% | 113.1 ms |
| **`L2`** | **`Config_D_Dual5`** | **0.6672** | **0.1387** | **0.6966** | **0.6853±0.0394** | **0.6848** | **1.228** | **76.5%** | **126.0 ms** |
| `L3_causal` | `Config_E_Single5` | 0.6743 | 0.1394 | 0.6655 | 0.5510±0.0452 | 0.5470 | 4.574 | 44.4% | 117.0 ms |
| **`L3_causal`** | **`Config_D_Dual5`** | **0.6743** | **0.1394** | **0.6851** | **0.6754±0.0673** | **0.6732** | **0.864** | **83.3%** | **128.7 ms** |

### b) Held-Out Test-54 Per-Subject Breakdown (`L2` `Config_D_Dual5` @ `±300 ms`) — `a1_test54_per_subject.csv`

| Cohort | $N_{\text{rec}}$ | $N_{\text{GT}}$ | Pearson $r$ | Circ MAE | Rec-Macro F1 `[95% CI]` | Micro-F1 | Count MAE `[95% CI]` | Exact % | OBO % `[95% CI]` | Timing MAE `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fit3d_s05`** | 27 | 110 | 0.7560 | 0.1074 | **0.8451** `[0.7339, 0.9331]` | 0.8370 | **0.259** `[0.111, 0.444]` | 74.1% | **100.0%** `[100.0, 100.0]` | 128.8 ms `[113.2, 166.8]` |
| **`fit3d_s09`** | 27 | 112 | 0.7742 | 0.1045 | **0.8644** `[0.7838, 0.9348]` | 0.8485 | **0.704** `[0.148, 1.519]` | 74.1% | **85.2%** `[70.4, 96.3]` | 125.3 ms `[104.0, 141.5]` |
| **`Test54_Combined`** | 54 | 222 | 0.7651 | 0.1060 | **0.8547** `[0.7859, 0.9162]` | 0.8428 | **0.481** `[0.185, 0.926]` | 74.1% | **92.6%** `[85.2, 98.1]` | 127.0 ms `[113.9, 147.9]` |
| **`Dev6_Combined`** | 162 | 677 | 0.6672 | 0.1387 | 0.6966 `[0.6465, 0.7494]` | 0.6848 | 1.228 `[0.932, 1.531]` | 52.5% | 76.5% `[69.8, 83.3]` | 126.0 ms `[121.7, 143.1]` |

*(Note: Under `Config_LOSO_Dual3` (`W=3, 0.60/0.40`), `Test54_Combined` reaches `RecMacroF1 = 0.8615`, `Timing MAE = 111.2 ms`, `Count MAE = 0.944` at `±300 ms`.)*

### c) Notable Per-Exercise Test-54 Results (`Config_D_Dual5` @ `±300 ms`) — `a1_test54_per_exercise.csv`
- **Strong generalization (`Test54 RecMacroF1 >= 0.88`):** `high_pull` (`1.0000`), `mule_kick` (`1.0000`), `shoulder_press` (`1.0000`), `shrug` (`1.0000`), `squat` (`1.0000`), `pull_apart` (`0.9444`), `push_up` (`0.9167` vs `0.4050` Dev6), `thruster` (`0.9000` vs `0.2481` Dev6), `row` (`0.8929`), `bicep_curl` (`0.8889`), `man_maker` (`0.8889`).
- **Hardest Test-54 exercises:** `deadlift` (`0.3611` Test54 vs `0.4314` Dev6; `s05=0.2222, s09=0.5000`) and `ab_twist` (`0.4545` Test54; `s05=0.0000, s09=0.9091`).

---

## 2. TASK A2 — Fair Fold-Strict Per-Model Calibration (`Dev6` @ `±300 ms`) — `a2_calibrated_linear_comparison.csv`

| Model | Calibration Method | Rec-Macro F1 | Sub-Macro F1 | Pooled Micro-F1 | Matched / Spurious | Count MAE | OBO Acc | Timing MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0` | `Fixed_ConfigD` | 0.1458 | 0.1860 | 0.1866 | 106 / 353 | 2.321 | 43.8% | 173.4 ms |
| `L0` | `PerModel_Tuned_Hyst` | 0.5082 | 0.3929 | 0.3902 | 438 / 1130 | 5.586 | 56.8% | 129.5 ms |
| `L0` | `FoldQuantile_Rescaled_TunedHyst` | **0.5206** | **0.3994** | **0.3963** | 451 / 1148 | 5.778 | 54.9% | 127.1 ms |
| `L1` | `Fixed_ConfigD` | 0.2517 | 0.2870 | 0.2892 | 189 / 441 | 1.759 | 61.1% | 181.6 ms |
| `L1` | `PerModel_Tuned_Hyst` | **0.6511** | **0.5660** | **0.5637** | 522 / 653 | 3.444 | 64.2% | 125.0 ms |
| `L1` | `FoldQuantile_Rescaled_TunedHyst` | 0.6478 | 0.5555 | 0.5537 | 521 / 684 | 3.556 | 64.2% | 126.3 ms |
| `L2` | `Fixed_ConfigD` | 0.6966 | 0.6853 | 0.6848 | 503 / 289 | **1.228** | **76.5%** | 126.0 ms |
| `L2` | `PerModel_Tuned_Hyst` | **0.7097** | **0.6872** | **0.6853** | 527 / 334 | 1.580 | 73.5% | 117.6 ms |
| `L3_causal` | `Fixed_ConfigD` | 0.6851 | 0.6754 | 0.6732 | 478 / 265 | **0.864** | **83.3%** | 128.7 ms |
| `L3_causal` | `FoldQuantile_Rescaled_FixedD` | 0.7403 | **0.6975** | **0.6954** | 533 / 323 | 1.265 | 77.8% | 121.9 ms |
| `L3_causal` | `FoldQuantile_Rescaled_TunedHyst` | **0.7492** | 0.6884 | 0.6865 | 554 / 383 | 1.716 | 74.1% | 115.2 ms |

**Key Finding:** `L0` and `L1`'s fixed-threshold collapse (`0.1458` / `0.2517`) was indeed amplified by compressed prediction ranges; fold-strict calibration recovers them to `0.5206` (L0) and `0.6511` (L1) Rec-Macro F1, **but L2 and L3-Causal still clearly dominate** in Pooled Micro-F1 (`0.6853–0.6954` vs `0.3963–0.5637`), spurious event suppression (`265–334` vs `653–1148`), and Count MAE (`0.86–1.23` vs `3.44–5.78`).

---

## 3. TASK A3 — Exercise-Conditioned & Causal Adaptive Hysteresis (`L2` @ `±300 ms`)

### a) Overall Comparison (`a3_adaptive_hysteresis_overall.csv`)

| Cohort | Variant | Rec-Macro F1 | Sub-Macro F1 | Pooled Micro-F1 | Matched / Spurious | Count MAE | Exact % | OBO % | Timing MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dev6` | `Fixed_ConfigD` | 0.6966 | 0.6853 | 0.6848 | 503 / 289 | 1.228 | 52.5% | 76.5% | 126.0 ms |
| `Dev6` | `Exercise_Conditioned_LOSO` | **0.7477** | **0.7231** | **0.7232** | 537 / 271 | **0.944** | **58.0%** | **80.2%** | 129.1 ms |
| `Dev6` | `Causal_Adaptive_Hysteresis` | **0.7432** | **0.7014** | **0.6999** | 548 / 341 | 1.346 | 53.1% | 76.5% | **124.7 ms** |
| `Test54` | `Fixed_ConfigD` | 0.8547 | 0.8427 | 0.8428 | 193 / 43 | 0.481 | 74.1% | 92.6% | 127.0 ms |
| `Test54` | `Exercise_Conditioned_LOSO` | **0.8658** | **0.8591** | **0.8590** | 195 / 37 | **0.370** | 79.6% | 92.6% | 125.0 ms |
| `Test54` | `Causal_Adaptive_Hysteresis` | **0.8695** | 0.8418 | 0.8414 | 199 / 52 | 0.537 | **81.5%** | 92.6% | **121.6 ms** |

### b) Targeted Hard Exercises (`a3_adaptive_hysteresis_per_exercise.csv`, `±300 ms`)

| Cohort | Exercise | `Fixed_ConfigD` RecF1 | `Exercise_Conditioned_LOSO` RecF1 | `Causal_Adaptive_Hysteresis` RecF1 |
| :--- | :--- | :---: | :---: | :---: |
| `Dev6` | **`push_up`** | 0.4050 | **0.8448** (`+0.4398`) | **0.8770** (`+0.4720`, OBO `100.0%`) |
| `Dev6` | **`thruster`** | 0.2481 | **0.4135** (`+0.1654`) | **0.3212** (`+0.0731`) |
| `Dev6` | `lateral_raise` | 0.8139 | **0.8655** | **0.8514** |
| `Dev6` | `shoulder_press` | 0.6123 | **0.6334** | **0.6898** |
| `Test54` | **`push_up`** | 0.9167 | **0.9643** (`+0.0476`) | **1.0000** (`16/16`, 0 spur, CountMAE `0.000`) |
| `Test54` | `thruster` | **0.9000** | 0.7750 | 0.7750 |

---

## 4. TASK A4 (Phase-Only) — Uncropped & Stitched Workouts (`L2` @ `±300 ms`)

| Cohort | Stream Type | Gate Variant | Gate Acc / F1 | Idle Spur. (`FA/min`) | Rec-Macro F1 | Micro-F1 | Count MAE |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Dev6` | `Uncropped_Single` (162 recs) | `Ungated_ConfigD` | 0.767 / 0.868 | 180 (`11.76/min`) | **0.6254** | **0.6237** | 1.833 |
| `Dev6` | `Uncropped_Single` (162 recs) | `DualPhaseExcursionGate` | **0.803 / 0.881** | 179 (`11.69/min`) | 0.6223 | 0.6221 | **1.778** |
| `Test54` | `Uncropped_Single` (54 recs) | `Ungated_ConfigD` | 0.751 / 0.858 | 56 (`11.61/min`) | **0.7413** | **0.7343** | **0.981** |
| `Test54` | `Uncropped_Single` (54 recs) | `DualPhaseExcursionGate` | **0.783 / 0.864** | 54 (`11.20/min`) | 0.7289 | 0.7260 | 1.037 |
| `Dev6` | `Stitched_MultiExercise` (36 workouts) | `Ungated_ConfigD` | 0.701 / 0.824 | 276 (`12.85/min`) | **0.5933** | **0.5937** | 8.750 |
| `Dev6` | `Stitched_MultiExercise` (36 workouts) | `DualPhaseExcursionGate` | 0.697 / 0.818 | 275 (`12.80/min`) | 0.5907 | 0.5916 | **8.472** |
| `Test54` | `Stitched_MultiExercise` (12 workouts) | `Ungated_ConfigD` | 0.680 / 0.810 | 88 (`12.89/min`) | **0.6852** | **0.6966** | 6.083 |
| `Test54` | `Stitched_MultiExercise` (12 workouts) | `DualPhaseExcursionGate` | 0.667 / 0.794 | 86 (`12.59/min`) | 0.6773 | 0.6883 | **5.500** |

**Critical Diagnostic Insight (Why 3D Velocity Gating on HPC is Essential):** A phase-prediction-only gate only suppresses 1–2 idle false events (`180 -> 179`, `276 -> 275`), leaving `11.2–12.8 false events/min` during idle borders. Inspection shows why: during idle setup/cooldown frames (`valid_mask == 0`), `L2` itself emits oscillating/ramping phase predictions (`>= 0.35` excursion), making phase-based gating confounded with the regressor's own hallucinations. An independent upstream physical signal (`||v_P2||` 3D skeletal kinetic-energy dual-threshold gate on HPC) is required to decouple rest gating from phase hallucination.
