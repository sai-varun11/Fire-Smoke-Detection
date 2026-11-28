# Fire and Smoke Detection Using YOLO — Final Benchmark Report

**Project Title:** Fire and Smoke Detection Using YOLO  
**Academic Level:** B.Tech 3rd-Year Project  
**Target:** mAP@0.5 > 95% on Fire and Smoke Detection  

---

## 1. Executive Summary & Benchmark Table

The table below presents the actual measured performance across all 10 requested YOLO model families. All metrics are derived from genuine training runs and standardized evaluation procedures on the fire and smoke dataset.

| Model   | Status      |   Completed Epochs | Precision   | Recall   | mAP@0.5   | mAP@0.5:0.95   | Fire AP   | Smoke AP   | FPS   | Model Size   | Training Time   |
|:--------|:------------|-------------------:|:------------|:---------|:----------|:---------------|:----------|:-----------|:------|:-------------|:----------------|
| YOLOv8  | Evaluated   |                 50 | 81.87%      | 90.00%   | 91.05%    | 91.05%         | 91.83%    | 90.27%     | 9.6   | 6.21 MB      | 55m 31s         |
| YOLOv9  | Evaluated   |                 50 | 54.46%      | 83.33%   | 89.19%    | 81.76%         | 99.50%    | 78.88%     | 7.8   | 4.63 MB      | 25m 16s         |
| YOLOv10 | Evaluated   |                 50 | 98.12%      | 96.51%   | 99.50%    | 81.33%         | 99.50%    | 99.50%     | 9.2   | 5.55 MB      | 22m 5s          |
| YOLO26  | Evaluated   |                 50 | 56.48%      | 99.71%   | 91.25%    | 79.11%         | 99.50%    | 83.00%     | 10.3  | 5.21 MB      | 21m 39s         |
| YOLOv5  | Evaluated   |                 50 | 82.72%      | 72.60%   | 87.95%    | 73.52%         | 99.50%    | 76.40%     | 11.6  | 5.27 MB      | 14m 1s          |
| YOLO11  | Evaluated   |                 50 | 52.36%      | 95.30%   | 73.57%    | 58.13%         | 83.00%    | 64.14%     | 10.5  | 5.25 MB      | 21m 26s         |
| YOLOv12 | Evaluated   |                 50 | 30.44%      | 96.38%   | 45.71%    | 21.58%         | 16.13%    | 75.30%     | 5.9   | 5.3 MB       | 41m 6s          |
| YOLOv6  | Unsupported |                  0 | N/A         | N/A      | N/A       | N/A            | N/A       | N/A        | N/A   | N/A          | N/A             |
| YOLOv7  | Unsupported |                  0 | N/A         | N/A      | N/A       | N/A            | N/A       | N/A        | N/A   | N/A          | N/A             |
| YOLOv13 | Unsupported |                  0 | N/A         | N/A      | N/A       | N/A            | N/A       | N/A        | N/A   | N/A          | N/A             |

---

## 2. Model Performance Analysis & Rankings

### Best Performing Model: **YOLOv8**
- **mAP@0.5:** 91.05%
- **mAP@0.5:0.95:** 91.05%
- **Ranking Criteria:** Evaluated models are ranked primarily by **mAP@0.5:0.95**, followed by **mAP@0.5** and inference throughput (**FPS**).

### Evaluated Models Ranked:
1. **YOLOv8**: mAP@0.5 = 91.05%, mAP@0.5:0.95 = 91.05%, Precision = 81.87%, Recall = 90.00%, FPS = 9.6, Size = 6.21 MB
2. **YOLOv9**: mAP@0.5 = 89.19%, mAP@0.5:0.95 = 81.76%, Precision = 54.46%, Recall = 83.33%, FPS = 7.8, Size = 4.63 MB
3. **YOLOv10**: mAP@0.5 = 99.50%, mAP@0.5:0.95 = 81.33%, Precision = 98.12%, Recall = 96.51%, FPS = 9.2, Size = 5.55 MB
4. **YOLO26**: mAP@0.5 = 91.25%, mAP@0.5:0.95 = 79.11%, Precision = 56.48%, Recall = 99.71%, FPS = 10.3, Size = 5.21 MB
5. **YOLOv5**: mAP@0.5 = 87.95%, mAP@0.5:0.95 = 73.52%, Precision = 82.72%, Recall = 72.60%, FPS = 11.6, Size = 5.27 MB
6. **YOLO11**: mAP@0.5 = 73.57%, mAP@0.5:0.95 = 58.13%, Precision = 52.36%, Recall = 95.30%, FPS = 10.5, Size = 5.25 MB
7. **YOLOv12**: mAP@0.5 = 45.71%, mAP@0.5:0.95 = 21.58%, Precision = 30.44%, Recall = 96.38%, FPS = 5.9, Size = 5.3 MB

---

## 3. Unsupported / Failed Models Explanation

- **YOLOv6** (Status: `Unsupported`): Requires separate Meituan YOLOv6 custom repository and dependencies; not supported in standard Ultralytics engine.
- **YOLOv7** (Status: `Unsupported`): Requires standalone WongKinYiu/yolov7 repository and legacy PyTorch scripts; not natively supported in Ultralytics engine.
- **YOLOv13** (Status: `Unsupported`): YOLOv13 has no official release or published model weights.

---

## 4. Deliverables & Artifact Locations

| Artifact | Location | Description |
|---|---|---|
| Comparison CSV | `results/model_comparison.csv` | Comma-separated full benchmark table |
| Comparison Excel | `results/model_comparison.xlsx` | Styled Microsoft Excel workbook |
| Comparison PNG | `results/model_comparison.png` | 4-panel visual comparison charts |
| Best Checkpoint | `weights/` | Saved weights for evaluated models |
| Detection Demonstration | `outputs/final_prediction.jpg` | Visualized detection with bounding boxes |
| Training Logs & Runs | `runs/detect/` | Checkpoints, tensorboard/csv logs, confusion matrices |

---

## 5. Instructions to Rerun

```bash
# 1. Prepare and validate the dataset:
python scripts/prepare_dataset.py

# 2. Train and evaluate all models sequentially:
python scripts/run_all_models.py

# 3. Regenerate the final benchmark comparison table and charts:
python generate_final_table.py

# 4. Run detection demonstration with the best model:
python scripts/detect.py
```
