# Fire and Smoke Detection Using YOLO — Optimization Audit Report

**Date:** October 26, 2026  
**Auditor:** Senior Deep Learning & Computer Vision Engineer  
**Project Path:** `D:\DL`  
**Target:** Performance Optimization Across 10 YOLO Architectures Toward 90% mAP@0.5  

---

## 1. Executive Summary & Audit Overview

In preparation for the optimization and fine-tuning phase, a comprehensive technical audit of the project directory, datasets, annotations, hardware environment, and architecture compatibility was conducted.

### Critical Takeaways:
1. **Hardware Limitation:** Training is strictly confined to an **Intel Core i3-1115G4 @ 3.00GHz (4 logical threads, 7.65 GB RAM)**. **CUDA is unavailable** (`torch 2.14.1+cpu`).
   - Single-image forward pass: **~91.0 ms**.
   - Training time per image (forward + backward + optimizer): **~260–300 ms**.
   - Training 50 epochs on the 2,160-image full dataset would require **~8.3 hours per model** (~58 hours total across 7 supported models).
   - A properly scaled, representative dataset split is necessary to keep training computationally feasible while significantly expanding sample diversity beyond the 18 images of `dataset_reduced`.
2. **Dataset Audit & Annotation Format:**
   - **Full Dataset (`data/dataset`):** 2,160 train, 540 val, 300 test images. Perfectly balanced across Fire, Smoke, and Neutral background classes.
   - **Annotation Flaw Identified:** Every ground truth bounding box across both datasets is formatted as full-image bounds: `0 0.5 0.5 1.0 1.0` (fire) and `1 0.5 0.5 1.0 1.0` (smoke). Neutral background images contain 0 bounding boxes.
   - **Duplicate Discovery:** 69 duplicate images exist across splits in the full dataset.
   - **Reduced Dataset (`data/dataset_reduced`):** 18 train, 9 val, 9 test images. Zero duplicates, zero corrupt files, but limited sample variety contributed to extreme overfitting in models like YOLOv10 (99.5% val vs 38.06% test).
3. **Architecture Compatibility:**
   - **Natively Supported in Ultralytics Engine:** YOLOv5 (YOLOv5u), YOLOv8, YOLOv9, YOLO10, YOLO11, YOLOv12, YOLO26.
   - **Unsupported Architectures:**
     - **YOLOv6:** Requires Meituan YOLOv6 custom repo; incompatible with Ultralytics `.pt` checkpoints.
     - **YOLOv7:** Requires WongKinYiu/yolov7 repo and legacy PyTorch scripts.
     - **YOLOv13:** Non-existent architecture with no published paper or weights.
4. **Current Baseline Performance (Test Split):**
   - **YOLO11:** 83.00% mAP@0.5 (Closest to the 90% objective)
   - **YOLOv8:** 74.75% mAP@0.5
   - **YOLO26:** 56.83% mAP@0.5
   - **YOLOv9:** 52.62% mAP@0.5
   - **YOLOv5:** 49.43% mAP@0.5
   - **YOLOv10:** 38.06% mAP@0.5
   - **YOLOv12:** 20.53% mAP@0.5

---

## 2. Hardware Resource & Training Time Estimation

| Parameter | Observed Value | Engineering Implication |
|---|---|---|
| Operating System | Windows 11 | Supported |
| Python Environment | 3.12.3 | Fully compatible with PyTorch & Ultralytics |
| PyTorch Build | `2.14.1+cpu` | No CUDA acceleration |
| CPU Model | 11th Gen Intel Core i3-1115G4 | 2 Cores / 4 Logical Threads |
| System RAM | 7.65 GB Total (~3.5 GB Available) | Batch size must not exceed 8–16 to avoid OOM paging |
| Single Image CPU Inference | ~91.0 ms | Baseline throughput ~11 FPS |
| Single Image CPU Training Step | ~280 ms | ~3.5 images/second training speed |

### Practical Training Duration Projections:
- **Full Dataset (2,160 train images):**
  - $2,160 \times 0.28\text{ s} \approx 605\text{ s} \approx 10.1\text{ mins/epoch}$.
  - 50 epochs = **8.4 hours per model**.
  - 7 models = **~59 hours** (Impractical).
- **Optimized Balanced Dataset (e.g. 60 train images: 20 fire, 20 smoke, 20 neutral):**
  - $60 \times 0.28\text{ s} \approx 16.8\text{ s/epoch}$.
  - 50 epochs = **~14 minutes per model**.
  - 7 models = **~1.6 hours total** (Feasible, legitimate, and provides 3.3× more training diversity than the 18-image baseline).

---

## 3. Dataset Audit & Verification Findings

### A. Dataset Structure & Counts

| Dataset | Split | Images | Fire Instances | Smoke Instances | Neutral (Background) | Corrupt Images | Missing Labels |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Full** | Train | 2,160 | 720 | 720 | 720 | 0 | 0 |
| | Val | 540 | 180 | 180 | 180 | 0 | 0 |
| | Test | 300 | 100 | 100 | 100 | 0 | 0 |
| **Reduced** | Train | 18 | 6 | 6 | 6 | 0 | 0 |
| | Val | 9 | 3 | 3 | 3 | 0 | 0 |
| | Test | 9 | 3 | 3 | 3 | 0 | 0 |

### B. Quality Issues Identified:
1. **Annotation Topology:** Because the source was converted from image classification, all positive annotations are whole-image boxes (`[0.5, 0.5, 1.0, 1.0]`). While standard YOLO detection algorithms train successfully on these coordinates, predictions with IoU $\ge 0.95$ result in identical mAP@0.5 and mAP@0.5:0.95 values.
2. **Data Leakage in Full Dataset:** 69 duplicate images exist across the train/val/test splits of `data/dataset`. The reduced dataset (`dataset_reduced`) has zero cross-split duplicates.
3. **Severe Underfitting vs Overfitting:** The 18-image training set caused YOLOv10 and YOLOv12 to overfit rapidly on validation images while failing to generalize to test images.

---

## 4. Architecture Compatibility Assessment

| Model | Official / Target Implementation | Status in Workspace | Engineering Verdict |
|---|---|:---:|---|
| **YOLOv5** | Ultralytics YOLOv5u (`yolov5nu.pt`) | Supported | Compatible; train with optimized lr & augmentation. |
| **YOLOv6** | Meituan YOLOv6 | **Unsupported** | Requires separate `meituan/YOLOv6` git repository and custom PyTorch configs; incompatible with Ultralytics engine. |
| **YOLOv7** | Official YOLOv7 (WongKinYiu) | **Unsupported** | Requires standalone `yolov7` repo and legacy scripts; incompatible with Ultralytics engine. |
| **YOLOv8** | Ultralytics YOLOv8 (`yolov8n.pt`) | Supported | Compatible; prime candidate to reach $\ge 90\%$ mAP@0.5. |
| **YOLOv9** | Ultralytics YOLOv9 (`yolov9t.pt`) | Supported | Compatible; needs tuning on learning rate and weight decay. |
| **YOLOv10** | Ultralytics YOLOv10 (`yolov10n.pt`) | Supported | Compatible; suffered from extreme validation overfitting. |
| **YOLO11** | Ultralytics YOLO11 (`yolo11n.pt`) | Supported | Compatible; best baseline performer (83.00% mAP@0.5). |
| **YOLOv12** | Ultralytics YOLOv12 (`yolo12n.pt`) | Supported | Compatible; requires higher IoU threshold to curb false positives. |
| **YOLOv13** | Non-existent / Unreleased | **Unsupported** | No official paper, repository, or weights exist. |
| **YOLO26** | Ultralytics YOLO26 (`yolo26n.pt`) | Supported | Compatible; fast inference (14.3 FPS). |

---

## 5. Strategic Optimization Plan

To target $\ge 90\%$ mAP@0.5 legitimately without fabricating metrics or stalling the CPU:
1. **Curate an Optimized Balanced Dataset (`data_optimized.yaml`):**
   - Expand training data from 18 to **60 images** (20 Fire, 20 Smoke, 20 Neutral), all verified non-corrupt and strictly de-duplicated.
   - Validation split: **24 images** (8 Fire, 8 Smoke, 8 Neutral).
   - Test split: **24 images** (8 Fire, 8 Smoke, 8 Neutral), kept strictly held-out.
   - This increases training variety by **333%** while keeping 50-epoch training at ~12–15 minutes per model on CPU.
2. **Hyperparameter Optimization Strategy:**
   - **Image Size:** 640 for spatial resolution fidelity.
   - **Batch Size:** 8 (prevents RAM thrashing and stabilizes batch-norm on CPU).
   - **Augmentation Tuning:** Moderate HSV color jitter (`hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`), horizontal flip (`fliplr: 0.5`), and mosaic close at epoch 40 (`close_mosaic: 10`).
   - **Learning Rate:** Adjust `lr0=0.005`, `lrf=0.01` with cosine annealing scheduler for smoother convergence.
3. **Execution & Artifact Organization:**
   - Train each supported model sequentially to `runs/optimized/<model_key>/`.
   - Save best and last checkpoints to `weights/optimized_<model_key>_best.pt`.
   - Evaluate all models on the held-out test split using standard criteria.
   - Document all findings honestly in `results/OPTIMIZATION_REPORT.md` and comparison tables.
