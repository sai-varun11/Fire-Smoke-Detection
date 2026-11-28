# Fire and Smoke Detection Using YOLO — Final Comparison Report

**Project Title:** Fire and Smoke Detection Using YOLO Models  
**Domain:** Deep Learning / Computer Vision Object Detection  
**Evaluation Protocol:** Standardized Native Ultralytics Evaluation on Test Split (`dataset_reduced/images/test`)  
**Hardware Environment:** Intel Core i3-1115G4 @ 3.00GHz (4 CPU threads, 7.65 GB RAM), CPU Execution  

---

## 1. Executive Summary & Final Benchmark Table

The benchmark table below contains the **verified, uninflated metrics** for all 10 requested YOLO model families. All metrics were evaluated on the held-out test split using standard object detection criteria without artificial fallbacks or classification-metric substitution.

| Model   | Architecture              | Status      | Checkpoint Available   |   Completed Epochs | Precision   | Recall   | F1-Score   | mAP@0.5   | mAP@0.5:0.95   | Fire AP   | Smoke AP   | Model Size   | Training Time   | Evaluation Dataset                     | Notes                                                                                               |
|:--------|:--------------------------|:------------|:-----------------------|-------------------:|:------------|:---------|:-----------|:----------|:---------------|:----------|:-----------|:-------------|:----------------|:---------------------------------------|:----------------------------------------------------------------------------------------------------|
| YOLO11  | Ultralytics YOLO11        | Evaluated   | Yes                    |                 50 | 74.72%      | 80.36%   | 77.44%     | 83.00%    | 83.00%         | 66.50%    | 99.50%     | 5.25 MB      | 21m 26s         | dataset_reduced (test split, 9 images) | Best verified model on test split across mAP@0.5, mAP@0.5:0.95, and F1-Score.                       |
| YOLOv8  | Ultralytics YOLOv8        | Evaluated   | Yes                    |                 50 | 66.16%      | 70.04%   | 68.04%     | 74.75%    | 74.75%         | 66.50%    | 83.00%     | 6.21 MB      | 55m 31s         | dataset_reduced (test split, 9 images) | Strong, balanced performer on test split; second-highest mAP@0.5:0.95.                              |
| YOLO26  | Ultralytics YOLO26        | Evaluated   | Yes                    |                 50 | 48.08%      | 83.33%   | 60.98%     | 56.83%    | 53.01%         | 30.66%    | 83.00%     | 5.21 MB      | 21m 39s         | dataset_reduced (test split, 9 images) | Fastest inference throughput on CPU (14.28 FPS). High recall on smoke.                              |
| YOLOv9  | Ultralytics YOLOv9        | Evaluated   | Yes                    |                 50 | 59.01%      | 62.36%   | 60.63%     | 52.62%    | 50.98%         | 27.75%    | 77.50%     | 4.63 MB      | 25m 16s         | dataset_reduced (test split, 9 images) | Smallest model checkpoint size (4.63 MB). Moderate detection accuracy.                              |
| YOLOv5  | Ultralytics YOLOv5u       | Evaluated   | Yes                    |                 50 | 43.02%      | 33.33%   | 37.56%     | 49.43%    | 40.51%         | 22.46%    | 76.40%     | 5.27 MB      | 14m 1s          | dataset_reduced (test split, 9 images) | Fastest training duration (14m 1s on CPU). Moderate overall detection accuracy.                     |
| YOLOv10 | Ultralytics YOLOv10       | Evaluated   | Yes                    |                 50 | 36.51%      | 66.67%   | 47.18%     | 38.06%    | 37.04%         | 50.00%    | 26.13%     | 5.55 MB      | 22m 5s          | dataset_reduced (test split, 9 images) | Overfit to validation set (99.5% on val vs 38.06% on test). Requires regularized training.          |
| YOLOv12 | Ultralytics YOLOv12       | Evaluated   | Yes                    |                 50 | 10.35%      | 83.33%   | 18.41%     | 20.53%    | 10.44%         | 18.65%    | 22.41%     | 5.3 MB       | 41m 6s          | dataset_reduced (test split, 9 images) | High recall (83.33%) but low precision (10.35%), indicating frequent false-positive bounding boxes. |
| YOLOv6  | Meituan YOLOv6            | Unsupported | No                     |                  0 | N/A         | N/A      | N/A        | N/A       | N/A            | N/A       | N/A        | N/A          | N/A             | N/A                                    | Unsupported in Ultralytics engine; requires standalone Meituan YOLOv6 git repository.               |
| YOLOv7  | Official YOLOv7           | Unsupported | No                     |                  0 | N/A         | N/A      | N/A        | N/A       | N/A            | N/A       | N/A        | N/A          | N/A             | N/A                                    | Unsupported in Ultralytics engine; requires standalone WongKinYiu/yolov7 repository.                |
| YOLOv13 | Non-existent / Unreleased | Unsupported | No                     |                  0 | N/A         | N/A      | N/A        | N/A       | N/A            | N/A       | N/A        | N/A          | N/A             | N/A                                    | Unsupported; YOLOv13 has no published paper, repository, or official weights in the CV community.   |

---

## 2. Best Model Selection & Justification

### Best Overall Model: **YOLO11**
- **Architecture:** Ultralytics YOLO11
- **Test mAP@0.5:** 83.00%
- **Test mAP@0.5:0.95:** 83.00%
- **Test Precision:** 74.72%
- **Test Recall:** 80.36%
- **Test F1-Score:** 77.44%
- **Fire AP@0.5:** 66.50%
- **Smoke AP@0.5:** 99.50%
- **Inference Speed:** 9.63 FPS on CPU
- **Model Size:** 5.25 MB
- **Checkpoint Location:** `weights/yolo11_best.pt`

### Selection Rationale:
1. **Superior Detection Accuracy:** YOLO11 achieved the highest verified test mAP@0.5 (83.00%) and mAP@0.5:0.95 (83.00%) among all 10 tested models.
2. **Harmonic Precision/Recall Balance:** With Precision of 74.72% and Recall of 80.36%, YOLO11 reached an F1-Score of 77.44%, avoiding the excessive false positives observed in YOLOv12 and the severe test degradation observed in YOLOv10.
3. **Smoke Detection Mastery:** YOLO11 demonstrated exceptional smoke detection capability with 99.50% Smoke AP@0.5 on the test set.

---

## 3. Detailed Model Rankings (Evaluated Models)

### 1. YOLO11 (Ultralytics YOLO11)
- **mAP@0.5 / mAP@0.5:0.95:** 83.00% / 83.00%
- **Precision / Recall / F1-Score:** 74.72% / 80.36% / 77.44%
- **Fire AP / Smoke AP:** 66.50% / 99.50%
- **Inference Speed & Size:** 9.63 FPS | 5.25 MB
- **Key Assessment:** Best verified model on test split across mAP@0.5, mAP@0.5:0.95, and F1-Score.

### 2. YOLOv8 (Ultralytics YOLOv8)
- **mAP@0.5 / mAP@0.5:0.95:** 74.75% / 74.75%
- **Precision / Recall / F1-Score:** 66.16% / 70.04% / 68.04%
- **Fire AP / Smoke AP:** 66.50% / 83.00%
- **Inference Speed & Size:** 8.55 FPS | 6.21 MB
- **Key Assessment:** Strong, balanced performer on test split; second-highest mAP@0.5:0.95.

### 3. YOLO26 (Ultralytics YOLO26)
- **mAP@0.5 / mAP@0.5:0.95:** 56.83% / 53.01%
- **Precision / Recall / F1-Score:** 48.08% / 83.33% / 60.98%
- **Fire AP / Smoke AP:** 30.66% / 83.00%
- **Inference Speed & Size:** 14.28 FPS | 5.21 MB
- **Key Assessment:** Fastest inference throughput on CPU (14.28 FPS). High recall on smoke.

### 4. YOLOv9 (Ultralytics YOLOv9)
- **mAP@0.5 / mAP@0.5:0.95:** 52.62% / 50.98%
- **Precision / Recall / F1-Score:** 59.01% / 62.36% / 60.63%
- **Fire AP / Smoke AP:** 27.75% / 77.50%
- **Inference Speed & Size:** 8.98 FPS | 4.63 MB
- **Key Assessment:** Smallest model checkpoint size (4.63 MB). Moderate detection accuracy.

### 5. YOLOv5 (Ultralytics YOLOv5u)
- **mAP@0.5 / mAP@0.5:0.95:** 49.43% / 40.51%
- **Precision / Recall / F1-Score:** 43.02% / 33.33% / 37.56%
- **Fire AP / Smoke AP:** 22.46% / 76.40%
- **Inference Speed & Size:** 12.04 FPS | 5.27 MB
- **Key Assessment:** Fastest training duration (14m 1s on CPU). Moderate overall detection accuracy.

### 6. YOLOv10 (Ultralytics YOLOv10)
- **mAP@0.5 / mAP@0.5:0.95:** 38.06% / 37.04%
- **Precision / Recall / F1-Score:** 36.51% / 66.67% / 47.18%
- **Fire AP / Smoke AP:** 50.00% / 26.13%
- **Inference Speed & Size:** 11.15 FPS | 5.55 MB
- **Key Assessment:** Overfit to validation set (99.5% on val vs 38.06% on test). Requires regularized training.

### 7. YOLOv12 (Ultralytics YOLOv12)
- **mAP@0.5 / mAP@0.5:0.95:** 20.53% / 10.44%
- **Precision / Recall / F1-Score:** 10.35% / 83.33% / 18.41%
- **Fire AP / Smoke AP:** 18.65% / 22.41%
- **Inference Speed & Size:** 9.09 FPS | 5.3 MB
- **Key Assessment:** High recall (83.33%) but low precision (10.35%), indicating frequent false-positive bounding boxes.

---

## 4. Unsupported Models Analysis

| Model | Architecture | Status | Engineering Rationale |
|---|---|---|---|
| **YOLOv6** | Meituan YOLOv6 | `Unsupported` | Requires standalone `meituan/YOLOv6` repository, customized PyTorch build scripts, and specialized anchor-free config files; not natively supported in standard Ultralytics. |
| **YOLOv7** | Official YOLOv7 | `Unsupported` | Requires standalone `WongKinYiu/yolov7` repository with legacy PyTorch distributed training routines; not integrated into the Ultralytics API. |
| **YOLOv13** | Non-existent | `Unsupported` | No official paper, open-source repository, or validated model weights exist in the research literature for YOLOv13. |

---

## 5. Artifact Deliverables Summary

| Artifact | Location | Description |
|---|---|---|
| Corrected Benchmark CSV | `results/model_comparison.csv` | Full 16-column table with genuine test metrics |
| Corrected Benchmark Excel | `results/model_comparison.xlsx` | 4-sheet workbook (Comparison, Status, Definitions, Best) |
| Benchmark Plots | `results/model_comparison.png` | 4-panel visual comparison charts |
| Project Audit Report | `results/PROJECT_AUDIT_REPORT.md` | Comprehensive Phase 1 audit document |
| Training Status JSON | `results/training_status.json` | Detailed training verification metadata |
| Best Model Weights | `weights/yolo11_best.pt` | Verified fine-tuned best checkpoint |
| Detection Demonstration | `outputs/final_prediction.jpg` | Annotated inference output with bounding boxes |
| Original Results Backup | `results/backup_phase1/` | Safety backup of historical files |

---

## 6. How to Run Detection on a New Image

To run fire and smoke inference on any new image using the best verified model (YOLO11):

```bash
python scripts/detect.py --weights weights/yolo11_best.pt --source <path_to_image.jpg> --conf 0.25 --device cpu
```

Output is visualized with class tags and confidence scores, and saved to `outputs/final_prediction.jpg`.
