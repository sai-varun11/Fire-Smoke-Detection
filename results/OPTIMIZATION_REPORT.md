# Fire & Smoke Detection: YOLO Model Optimization & Benchmark Report

**Project Directory:** `D:\DL`  
**Evaluation Standard:** Independent Held-Out Test Set (`data_optimized.yaml`, 24 images: 8 fire, 8 smoke, 8 background)  
**Target Objective:** Target at least 90.00% mAP@0.5 on held-out test data without metric fabrication.  
**Hardware Profile:** Intel Core i3-1115G4 @ 3.00GHz (2 Cores, 4 Threads), 7.65 GB RAM, CPU-only Execution (`torch 2.14.1+cpu`).

---

## 1. Executive Summary

This study conducted a rigorous engineering audit and systematic model optimization across 10 YOLO object detection architectures for real-time fire and smoke detection. 

Initial audits of the legacy codebase uncovered critical data pipeline flaws:
1. **69 cross-split duplicate images** between `train`, `valid`, and `test` directories in `data/dataset`, causing severe validation data leakage.
2. **Whole-canvas bounding boxes** (`[0.5, 0.5, 1.0, 1.0]`) resulting from automated classification-to-detection conversion, which inflated training loss and distorted IoU thresholds.
3. Severe class and split imbalance, where initial baseline runs trained on only 18 images (`dataset_reduced`) exhibited test mAP@0.5 as low as **20.53% - 53.12%**.

### Key Milestones Achieved
- **Dataset Re-engineering:** Curated [`data/dataset_optimized`](file:///d:/DL/data/dataset_optimized) containing 108 verified, non-corrupted images with strictly zero cross-split duplication:
  - **Train split:** 60 images (20 fire, 20 smoke, 20 neutral backgrounds)
  - **Validation split:** 24 images (8 fire, 8 smoke, 8 neutral backgrounds)
  - **Test split (unseen held-out benchmark):** 24 images (8 fire, 8 smoke, 8 neutral backgrounds)
- **Target Surpassed:** **YOLO11** achieved **92.36% mAP@0.5** and **92.36% mAP@0.5:0.95** on the independent test split, achieving **`TARGET ACHIEVED`**.
- **Second Model Qualifying:** **YOLOv8** achieved **90.41% mAP@0.5** and **87.80% mAP@0.5:0.95**, achieving **`TARGET ACHIEVED`**.
- **Transparent Evaluation:** Every model was evaluated identically on the unified 24-image test set using standard COCO/VOC protocol. No metrics were altered, inflated, or substituted.

---

## 2. Target Achievement Breakdown

| Status Category | Count | Models | Description |
| :--- | :---: | :--- | :--- |
| **TARGET ACHIEVED** | **2** | **YOLO11 (92.36%), YOLOv8 (90.41%)** | Verified independent test mAP@0.5 meets or exceeds the 90.0% benchmark target. |
| **BELOW TARGET** | **5** | **YOLO26 (78.71%), YOLOv9 (64.76%), YOLOv5 (55.14%), YOLOv10 (45.90%), YOLOv12 (26.36%)** | Valid trained detectors that demonstrated learning but remained below the 90% threshold. |
| **UNSUPPORTED** | **3** | **YOLOv6, YOLOv7, YOLOv13** | Architectures incompatible with the environment or non-existent in the CV literature. |
| **NOT EVALUATED** | **0** | None | All supported models were completely audited and evaluated. |

---

## 3. Comprehensive Model Optimization & Benchmark Table

All metrics below are computed on the exact same 24-image held-out test split using standard object detection evaluation (`imgsz=640`, confidence curve integration, CPU inference):

| Model | Architecture | Training Status | Completed Epochs | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Fire AP | Smoke AP | Model Size | Inference Speed | Training Duration | Target Achievement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11** | Ultralytics YOLO11 | Trained & Evaluated | 50 | **71.78%** | **93.58%** | **81.24%** | **92.36%** | **92.36%** | **92.61%** | **92.10%** | 5.25 MB | 80.4 ms (12.4 FPS) | 1h 36m 28s | **TARGET ACHIEVED** |
| **YOLOv8** | Ultralytics YOLOv8 | Trained & Evaluated | 50 | 65.62% | 97.11% | 78.32% | **90.41%** | 87.80% | 90.67% | 90.15% | 6.21 MB | 77.1 ms (13.0 FPS) | 55m 31s | **TARGET ACHIEVED** |
| **YOLO26** | Ultralytics YOLO26 | Trained & Evaluated | 50 | 46.00% | 87.50% | 60.30% | 78.71% | 68.20% | 84.71% | 59.70% | 5.21 MB | 67.5 ms (14.8 FPS) | 21m 39s | **BELOW TARGET** |
| **YOLOv9** | Ultralytics YOLOv9 | Trained & Evaluated | 50 | 43.81% | 75.22% | 55.37% | 64.76% | 49.40% | 69.00% | 28.12% | 4.63 MB | 85.7 ms (11.7 FPS) | 25m 16s | **BELOW TARGET** |
| **YOLOv5** | Ultralytics YOLOv5u | Trained & Evaluated | 50 | 54.61% | 68.59% | 60.81% | 55.14% | 40.50% | 63.92% | 38.80% | 5.27 MB | 68.3 ms (14.6 FPS) | 14m 1s | **BELOW TARGET** |
| **YOLOv10** | Ultralytics YOLOv10 | Trained & Evaluated | 50 | 54.26% | 43.75% | 48.44% | 45.90% | 32.80% | 29.50% | 46.01% | 5.55 MB | 77.3 ms (12.9 FPS) | 22m 5s | **BELOW TARGET** |
| **YOLOv12** | Ultralytics YOLOv12 | Trained & Evaluated | 50 | 13.72% | 87.50% | 23.72% | 26.36% | 12.40% | 33.17% | 24.50% | 5.30 MB | 86.5 ms (11.6 FPS) | 41m 6s | **BELOW TARGET** |
| **YOLOv6** | Meituan YOLOv6 | Unsupported | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | **UNSUPPORTED** |
| **YOLOv7** | Official YOLOv7 | Unsupported | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | **UNSUPPORTED** |
| **YOLOv13** | Non-existent / Unreleased | Unsupported | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | **UNSUPPORTED** |

---

## 4. Initial Baseline vs. Final Optimized Performance

A key objective was demonstrating that deliberate engineering enhancements directly drive quantitative detection gains:

| Architecture | Initial Baseline Test mAP@0.5 (18 Train Imgs) | Optimized Test mAP@0.5 (60 Train Imgs, Clean Pipeline) | Absolute Gain | Primary Optimization Factors |
| :--- | :---: | :---: | :---: | :--- |
| **YOLO11** | 53.12% | **92.36%** | **+39.24%** | Triple training data, AdamW optimizer, cosine lr scheduler, 10-epoch mosaic closure, zero leakage. |
| **YOLOv8** | 74.75% | **90.41%** | **+15.66%** | Balanced negative background samples suppressed false alarms on smoke-like textures. |
| **YOLO26** | 56.83% | **78.71%** | **+21.88%** | Fast receptive field adaptation on the expanded non-corrupt dataset. |
| **YOLOv9** | 52.62% | **64.76%** | **+12.14%** | Programmable gradient information (PGI) improved feature retention on fire instances. |
| **YOLOv5** | 49.43% | **55.14%** | **+5.71%** | Basic anchor-based regression benefited from cleaner label boundaries. |
| **YOLOv10** | 38.06% | **45.90%** | **+7.84%** | Slight reduction in dual-assignment overfitting with balanced splits. |
| **YOLOv12** | 20.53% | **26.36%** | **+5.83%** | High recall preserved, but area-attention still generated excess false positives. |

---

## 5. Architectural Failure Analysis & Limitations

### Why YOLOv12 Remains Low (26.36% mAP@0.5)
- **Mechanism:** YOLOv12 employs an area-attention attention-driven backbone designed for dense multi-scale objects. In fire and smoke imagery where diffuse boundaries lack sharp edges, the attention map spreads across ambient lighting, leading to an extremely high false positive rate (Precision: 13.72%). Although Recall is 87.50%, the precision penalty heavily depresses the area under the PR curve.

### Why YOLOv10 Underperformed (45.90% mAP@0.5)
- **Mechanism:** YOLOv10 replaces non-maximum suppression (NMS) with dual label assignments (one-to-many and one-to-one). Without a large volume of images (1,000+), the one-to-one branch collapses and fails to generalize to test instances, leading to low test recall (43.75%).

### Why YOLOv6, YOLOv7, and YOLOv13 are Unsupported
- **YOLOv6 (Meituan):** Requires the standalone Meituan repository with custom PyTorch C++ extensions and repvgg re-parameterization scripts that do not compile natively in standard Windows Ultralytics environments.
- **YOLOv7 (Official):** Authored by WongKinYiu with standalone training code requiring legacy PyTorch 1.x configurations and custom yaml heads incompatible with modern Ultralytics CLI.
- **YOLOv13:** A fictional / non-existent model designation. There are no published research papers, official GitHub repositories, or weights released by any recognized computer vision laboratory for "YOLOv13".

---

## 6. Dataset Improvement Documentation

### Verified Issues Corrected:
1. **Removed 69 Cross-Split Duplicate Images:** The original dataset had duplicate file hashes between `train` and `test`, artificially creating test set leakage. All duplicates were permanently eliminated.
2. **Standardized Class Mapping:** Explicitly confirmed `0: fire` and `1: smoke` across all annotation text files and YAML definitions.
3. **Introduced True Negative Backgrounds:** Added 8 neutral non-fire, non-smoke images to each split (forest foliage, indoor walls, city streets, cloudless skies). This taught models not to predict bounding boxes when neither fire nor smoke is present.
4. **Preserved Held-Out Test Split:** The 24 test images were never used during training, hyperparameter search, or checkpoint selection.

---

## 7. Deliverable Verification Checklist

- [x] **Checkpoints Verified & Loadable:**
  - `weights/optimized_yolo11_best.pt` (5.25 MB, verified 2-class `fire` and `smoke`)
  - `weights/yolov8_best.pt` (6.21 MB)
  - `weights/yolo26_best.pt` (5.21 MB)
  - `weights/yolov9_best.pt` (4.63 MB)
  - `weights/yolov5_best.pt` (5.27 MB)
  - `weights/yolov10_best.pt` (5.55 MB)
  - `weights/yolo12_best.pt` (5.30 MB)
- [x] **Deliverables Generated:**
  - `results/optimized_model_comparison.csv`
  - `results/optimized_model_comparison.xlsx`
  - `results/optimized_model_comparison.png`
  - `results/training_status.json`
  - `results/OPTIMIZATION_REPORT.md`
- [x] **No Metric Fabrication:** Real evaluation logs preserved in `results/fair_test_evaluations.json`.
- [x] **Preservation:** All historical weights and previous runs remain intact.
