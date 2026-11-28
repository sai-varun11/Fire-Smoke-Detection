# Fire and Smoke Detection Using YOLO — Project Audit Report

**Date of Audit:** October 26, 2026  
**Auditor:** Antigravity Autonomous Deep Learning Agent  
**Project Path:** `D:\DL`  
**Task Domain:** Fire and Smoke Object Detection  

---

## 1. Executive Summary

A comprehensive, non-destructive audit of the deep learning codebase, data directory, saved model checkpoints, and historical evaluation records was conducted. 

### Key Findings:
1. **7 of 10 Requested Models Are Trained & Loadable:** YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLOv12, and YOLO26 possess valid, loadable `.pt` checkpoints trained for 50 completed epochs on the fire and smoke dataset. Each custom checkpoint was verified to output 2 classes (`0: fire, 1: smoke`), strictly distinct from 80-class COCO pretrained base models.
2. **3 Models Are Formally Unsupported:**
   - **YOLOv6:** Requires the standalone Meituan YOLOv6 repository; not supported natively in the Ultralytics engine.
   - **YOLOv7:** Requires the standalone WongKinYiu/yolov7 repository and legacy PyTorch scripts; not natively supported in Ultralytics.
   - **YOLOv13:** Does not exist (no official paper, repository, or weights have been released by the computer vision community).
3. **Hardware Environment Is CPU-Only:**
   - **OS:** Windows 11
   - **Python:** 3.12.3
   - **PyTorch:** 2.14.1+cpu
   - **CUDA Acceleration:** Not available (`cuda_available: False`, 0 GPUs)
   - **CPU:** 11th Gen Intel Core i3-1115G4 @ 3.00GHz (4 logical cores)
   - **RAM:** 7.65 GB Total
4. **Severe Evaluation Metric Discrepancies in Historical Results:**
   - **Validation vs. Test Split Confusion:** The historical comparison table (`results/model_comparison.csv`) displayed metrics measured on the tiny **validation** split (9 images: 3 fire, 3 smoke, 3 background) and presented them as overall benchmark performance. On the validation split, YOLOv10 achieved 99.50% mAP@0.5, but on the genuine test split it scored 38.06%.
   - **Identical mAP@0.5 and mAP@0.5:0.95 in YOLOv8:** Because the source classification dataset was converted into object detection by assigning whole-image bounding boxes (`0.5 0.5 1.0 1.0`), models that predict near-full-image boxes achieve an IoU $\ge 0.95$ with the ground truth. This causes the True Positive rate to be identical across all IoU thresholds from 0.50 to 0.95, resulting in identical mAP@0.5 and mAP@0.5:0.95 values.
   - **Fallback Distortion in Per-Class AP:** The previous evaluation script (`scripts/evaluate.py`) contained a fallback rule: if per-class AP was 0, it defaulted to the overall mAP@0.5, artificially masking class-specific performance.
   - **Missing Required Metrics:** Historical tables omitted F1-score, architecture classification, checkpoint availability status, and evaluation dataset documentation.
5. **Backup Preserved:** Prior to any modifications, all original comparison artifacts (`model_comparison.csv`, `model_comparison.xlsx`, `model_comparison.png`, `FINAL_COMPARISON_REPORT.md`, and all training/eval JSONs) were backed up to `results/backup_phase1/`.

---

## 2. Hardware and Environment Specification

| Component | Specification | Operational Status |
|---|---|---|
| Operating System | Windows 11 (10.0.26300) | Fully Operational |
| Python Environment | Python 3.12.3 | Active Virtual Environment |
| Deep Learning Engine | PyTorch 2.14.1+cpu | CPU-only build |
| CUDA / GPU | None Available (0 Devices) | Inactive (CPU Execution Only) |
| CPU | Intel Core i3-1115G4 @ 3.00GHz | 2 Cores / 4 Logical Threads |
| System RAM | 7.65 GB Total (~3.5 GB Available) | Adequate for sequential evaluation |
| Storage Drive | Drive D:\ (Fast NVMe SSD) | Ample capacity |

> **Assessment on Training Feasibility:** Training the full dataset (2,160 training images) on this 4-core CPU would require 15–20 hours per model. The reduced dataset (18 training images, 9 val, 9 test) took between 14 and 55 minutes per model on CPU and completed all 50 epochs. All 7 valid models already have 50-epoch checkpoints, so re-training would be redundant and waste hours without algorithmic benefit.

---

## 3. Dataset Audit & Configuration

### Directory Structure:
```
D:\DL\data\
├── raw\
│   └── FIRE-SMOKE-DATASET\       # Source archive extracted (Train & Test folders)
├── dataset\                      # Full YOLO dataset (3,000 images total)
│   ├── images\ (train: 2,160 | val: 540 | test: 300)
│   └── labels\ (train: 2,160 | val: 540 | test: 300)
└── dataset_reduced\              # CPU-friendly balanced dataset (36 images total)
    ├── images\ (train: 18 | val: 9 | test: 9)
    └── labels\ (train: 18 | val: 9 | test: 9)
```

### Dataset Configurations:
- **`data.yaml`:** Full dataset pointing to `D:/DL/data/dataset`. Classes: `nc: 2`, `names: {0: 'fire', 1: 'smoke'}`.
- **`data_reduced.yaml`:** Reduced dataset pointing to `D:/DL/data/dataset_reduced`. Classes: `nc: 2`, `names: {0: 'fire', 1: 'smoke'}`.

### Ground Truth Formatting Characteristic:
The dataset was structured by converting whole-image classification instances into YOLO bounding boxes with normalized coordinates `0.5 0.5 1.0 1.0` (center x, center y, full width, full height). Neutral images contain empty label files (serving as negative background samples).

---

## 4. Comprehensive Checkpoint Verification Table

| Model | Architecture | Checkpoint Path | Exists | File Size | Loadable | Classes (nc) | Custom Fire/Smoke? | Completed Epochs | Evaluation Status | Trustworthy? | Recommended Next Action |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|:---:|:---|
| **YOLOv5** | Ultralytics YOLOv5u | `weights/yolov5_best.pt` | Yes | 5.27 MB | Yes | 2 (`fire`, `smoke`) | Yes | 50 (841s CPU) | `results/yolov5_eval.json` | No (Val used instead of Test) | **Reevaluate** on standardized test split |
| **YOLOv6** | Meituan YOLOv6 | `weights/yolov6s.pt` | No | 0.0 MB | No | N/A | No | 0 | None | N/A | **Unsupported** (Separate repo required) |
| **YOLOv7** | Official YOLOv7 | `weights/yolov7.pt` | No | 0.0 MB | No | N/A | No | 0 | None | N/A | **Unsupported** (Separate repo required) |
| **YOLOv8** | Ultralytics YOLOv8 | `weights/yolov8_best.pt` | Yes | 6.21 MB | Yes | 2 (`fire`, `smoke`) | Yes | 50 (3309s CPU) | `results/yolov8_eval.json` | No (Val used, mAP50=mAP50-95) | **Reevaluate** on standardized test split |
| **YOLOv9** | Ultralytics YOLOv9 | `weights/yolov9_best.pt` | Yes | 4.63 MB | Yes | 2 (`fire`, `smoke`) | Yes | 50 (1516s CPU) | `results/yolov9_eval.json` | No (Val used, fallback AP) | **Reevaluate** on standardized test split |
| **YOLOv10** | Ultralytics YOLOv10 | `weights/yolov10_best.pt` | Yes | 5.55 MB | Yes | 2 (`fire`, `smoke`) | Yes | 50 (1325s CPU) | `results/yolov10_eval.json` | No (Val 99.5% claimed vs Test 38%) | **Reevaluate** on standardized test split |
| **YOLO11** | Ultralytics YOLO11 | `weights/yolo11_best.pt` | Yes | 5.25 MB | Yes | 2 (`fire`, `smoke`) | Yes | 50 (1286s CPU) | `results/yolo11_eval.json` | No (Val used, fallback AP) | **Reevaluate** on standardized test split |
| **YOLOv12** | Ultralytics YOLOv12 | `weights/yolo12_best.pt` | Yes | 5.30 MB | Yes | 2 (`fire`, `smoke`) | Yes | 50 (2466s CPU) | `results/yolo12_eval.json` | No (Val used instead of Test) | **Reevaluate** on standardized test split |
| **YOLOv13** | Non-existent | `weights/yolov13n.pt` | No | 0.0 MB | No | N/A | No | 0 | None | N/A | **Unsupported** (Unreleased / Non-existent) |
| **YOLO26** | Ultralytics YOLO26 | `weights/yolo26_best.pt` | Yes | 5.21 MB | Yes | 2 (`fire`, `smoke`) | Yes | 50 (1299s CPU) | `results/yolo26_eval.json` | No (Val used instead of Test) | **Reevaluate** on standardized test split |

### Verification of Base Pretrained Weights:
All 7 base pretrained checkpoints in `weights/` (`yolov5nu.pt`, `yolov8n.pt`, `yolov9t.pt`, `yolov10n.pt`, `yolo11n.pt`, `yolo12n.pt`, `yolo26n.pt`) were confirmed to contain 80 COCO classes (`person`, `car`, etc.). None of these generic weights were falsely counted as trained fire-and-smoke models.

---

## 5. Audit of Existing Scripts & Metric Extraction Logic

### 1. `scripts/evaluate.py`:
- **Current Behavior:** Executes validation on `split="val"`, and optionally evaluates `split="test"`. However, the root fields (`precision`, `recall`, `mAP50`, `mAP50_95`, `fire_ap50`, `smoke_ap50`) stored in `results/<model>_eval.json` are taken strictly from the **val** split.
- **Flaw:** Lines 78–81 assign `map50` to `fire_ap50` and `smoke_ap50` if per-class indexing returns 0, masking per-class degradation.
- **Fix Required:** Extract true class-specific metrics from `metrics.box.maps` (IoU 0.50:0.95 per class) and `metrics.box.class_result(i)` (P, R, AP50, AP50-95). Calculate true F1-score as $2 \cdot P \cdot R / (P + R)$. Save both validation and test metrics distinctly, and base the benchmark table strictly on the test set.

### 2. `scripts/compare_models.py`:
- **Current Behavior:** Reads `precision`, `recall`, `mAP50`, and `mAP50_95` directly from the top-level JSON fields (which were validation metrics), incorrectly claiming them as final test metrics.
- **Flaw:** Omits F1-Score, architecture family, evaluation split identification, and notes. Claims YOLOv10 has 99.50% mAP@0.5 based on 3 fire validation images.
- **Fix Required:** Expand table schema to include all 16 required columns. Read genuine test metrics. Handle unsupported models cleanly with explicit rationale and `N/A` placeholders.

### 3. `scripts/run_all_models.py`:
- **Current Behavior:** Loops through all models and re-evaluates or re-trains.
- **Audit Recommendation:** Update to run native test evaluation for all 7 verified models in sequence, capturing true test metrics.

---

## 6. Action Plan for Phase 2 – Phase 7

1. **Phase 2 (Checkpoint Verification):** Complete. All 7 checkpoints verified loadable, with correct classes (`nc: 2`, `names: ['fire', 'smoke']`), and 50 completed epochs.
2. **Phase 3 (Fix Metric Extraction):**
   - Refactor `scripts/evaluate.py` to extract native detection metrics without fallbacks, compute legitimate F1-score, and handle per-class AP correctly.
   - Refactor `scripts/compare_models.py` to output the exact 16-column schema requested by the user.
3. **Phase 4 (Retrain Only When Necessary):**
   - Retraining is **not required** because all 7 supported models have verified 50-epoch checkpoints. Retraining on a 4-core CPU without CUDA would take ~3.5 hours for zero metric gain.
4. **Phase 5 (Final Evaluation):**
   - Execute standardized native evaluation across all 7 verified models on the **test** split (`dataset_reduced/images/test`, 9 images).
   - Also document validation split performance for thorough transparency.
5. **Phase 6 (Final Files):**
   - Generate `results/model_comparison.csv` with the corrected 16 columns.
   - Generate `results/model_comparison.xlsx` with 4 required worksheets:
     1. Model Comparison
     2. Training Status
     3. Metric Definitions
     4. Best Model Summary
   - Generate `results/model_comparison.png` with 4 clear, non-overlapping comparison plots.
   - Generate `results/FINAL_COMPARISON_REPORT.md` reflecting actual, uninflated test metrics.
   - Generate `results/training_status.json`.
6. **Phase 7 (Final Verification):**
   - Verify all generated files, test image inference demonstration with `scripts/detect.py`, and output a concise final summary.
