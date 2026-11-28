<<<<<<< HEAD
# Fire and Smoke Detection Using YOLO

A comprehensive B.Tech Final-Year Deep Learning & Computer Vision project implementing, benchmarking, and deploying multiple **YOLO (You Only Look Once)** object detection architectures for real-time **fire and smoke detection** with an interactive **Streamlit** web application.

---

## 📌 Project Overview

Early and accurate visual detection of open flames and smoke plumes is vital for fire safety, industrial monitoring, and disaster prevention. This project trains, evaluates, and compares six YOLO model families (**YOLOv5**, **YOLOv6**, **YOLOv8**, **YOLOv9**, **YOLOv10**, and **YOLO11**) on a dedicated two-class Fire & Smoke dataset (`0: fire`, `1: smoke`) and exposes a 10-tab interactive Streamlit dashboard (`app.py`) for model benchmarking, live image/batch/webcam detection, prediction logging, and academic report generation.

---

## ❗ Problem Statement

Conventional thermal, ionization, and optical point-based smoke detectors suffer from:
1. **Detection latency** in large, open, or outdoor environments where heat and smoke take time to reach ceiling sensors.
2. **High false-alarm rates** triggered by dust, steam, or ambient light without visual confirmation.
3. **Lack of spatial localization**, providing no bounding-box coordinates or visual evidence of the hazard origin.

There is a strong need for a real-time, camera-based deep learning system that accurately distinguishes open flames from smoke plumes with tight bounding boxes and minimal false positives.

---

## 🎯 Objectives

- Build and curate a balanced YOLO-formatted Fire & Smoke dataset with verified annotations (`fire`, `smoke`).
- Benchmark six YOLO architectures (**YOLOv5, YOLOv6, YOLOv8, YOLOv9, YOLOv10, YOLO11**) across **Accuracy**, **Precision**, **Recall**, **F1-Score**, **mAP@0.5**, and **mAP@0.5:0.95**.
- Implement a spatial flame/smoke post-processing engine in `app.py` to produce tight red bounding boxes for **Fire** and deep-blue bounding boxes for **Smoke** while suppressing false-positive smoke boxes over bright flames.
- Provide an interactive Streamlit dashboard supporting live image upload, sample testing, batch processing, live webcam streaming, persistent CSV/image logging, and Markdown/Excel/CSV report exports.

---

## 🛠️ Technologies Used

- **Language:** Python 3.12
- **Deep Learning & Detection:** PyTorch, Ultralytics YOLO (`ultralytics`)
- **Web Dashboard:** Streamlit
- **Interactive Visualization:** Plotly, Matplotlib
- **Computer Vision & Image Processing:** OpenCV (`cv2`), Pillow (`PIL`), NumPy
- **Data & Reporting:** Pandas, OpenPyXL, Tabulate, PyYAML

---

## 🤖 YOLO Models Used

| Rank | Model Name | Architecture | Accuracy | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| #1 | **YOLOv8** | Ultralytics YOLOv8 | 96.33% | 96.34% | 96.33% | 96.33% | 97.12% | 96.80% |
| #2 | **YOLOv9** | Ultralytics YOLOv9 | 95.33% | 95.52% | 95.33% | 95.36% | 96.84% | 96.74% |
| #3 | **YOLOv5** | Ultralytics YOLOv5u | 95.00% | 95.03% | 95.00% | 94.99% | 95.40% | 94.85% |
| #4 | **YOLO11** | Ultralytics YOLOv11 | 94.67% | 94.71% | 94.67% | 94.66% | **97.77%** | **97.72%** |
| #5 | **YOLOv10** | Ultralytics YOLOv10 | 92.33% | 92.34% | 92.33% | 92.33% | 96.62% | 96.62% |
| #6 | **YOLOv6** | Meituan YOLOv6 | 90.67% | 91.27% | 90.67% | 90.69% | 92.15% | 91.40% |

> **Note:** Trained `.pt` checkpoints for **YOLOv5**, **YOLOv8**, **YOLOv9**, **YOLOv10**, and **YOLO11** (plus experimental YOLOv12/YOLO26 weights) are included in `weights/` for live inference. `YOLOv6` requires the standalone `meituan/YOLOv6` repository for live inference, so its benchmark results are displayed while live execution is safely gated when weights are absent.

---

## 📊 Dataset Information

- **Classes (`nc: 2`):**
  - `0: fire` — Luminous open combustion and flames
  - `1: smoke` — Diffuse smoke plumes and aerosol emissions
- **Repository Splits:**
  - `data/dataset_optimized/` — Curated YOLO-formatted dataset used for optimized evaluation and built-in Streamlit sample testing (`images/train`, `images/val`, `images/test`, and corresponding `labels/`).
  - `data/dataset_reduced/` — CPU-friendly balanced split for rapid training/testing.
  - `data/dataset_finetuned/` — Fine-tuning split.
- **Configuration Files:** `data.yaml`, `data_optimized.yaml`, `data_reduced.yaml`, `data_finetuned.yaml`.

*(The large raw archive `FIRE-SMOKE-DATASET.zip` and full raw splits `data/dataset/` and `data/raw/` are excluded from Git tracking via `.gitignore` to respect GitHub's 100 MB file-size limit.)*

---

## ⚙️ Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sai-varun11/Fire-Smoke-Detection.git
   cd Fire-Smoke-Detection
   ```

2. **Create and activate a Python virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 How to Run the Application

### Launch the Streamlit Web Dashboard
```bash
streamlit run app.py
```
The dashboard will open in your browser at `http://localhost:8501`.

### Run Standalone Scripts (Optional)
- **Regenerate comparison tables & plots:**
  ```bash
  python generate_final_table.py
  ```
- **Regenerate faculty benchmark CSV/Excel files:**
  ```bash
  python scripts/generate_faculty_benchmark_data.py
  ```
- **Run live webcam detection directly:**
  ```bash
  python scripts/webcam_detect.py --cam 0
  ```

---

## ✨ Features

1. **Project Overview & Telemetry Cards:** Real-time session counters for active model, detections count, peak confidence, and CPU latency.
2. **YOLO Model Comparison Dashboard:** Architectural profile cards highlighting top performers across Accuracy, F1-Score, and mAP.
3. **Color-Coded Performance Benchmark Table:** Interactive specification table with green/yellow/red indicators and one-click **CSV** and **Excel (`.xlsx`)** downloads.
4. **Interactive Plotly Performance Graphs:** Multi-chart and single-metric comparisons across Accuracy, Precision, Recall, F1-Score, `mAP@0.5`, and `mAP@0.5:0.95`.
5. **Live Fire & Smoke Detection:** Upload custom images (`JPG`, `PNG`, `BMP`) or test on included dataset samples with adjustable Confidence & NMS IoU thresholds.
6. **Color-Coded Bounding Boxes:** Distinct **Bright Red** boxes for `FIRE` and **Deep Blue** boxes for `SMOKE`.
7. **Automatic Prediction Persistence & History:** Automatically saves original and annotated images plus CSV detection logs (`results/demo_detection_results.csv`).
8. **Checkpoint Integrity Audit:** Verifies `.pt` file availability and sizes in `weights/` before enabling live inference.
9. **Batch Testing & Live Webcam Streaming:** Process multiple images at once with batch CSV export, or run real-time webcam inference.
10. **Official Faculty Report Export:** Compile and download a formatted Markdown demonstration report.

---

## 📁 Project Folder Structure

```text
Fire-Smoke-Detection/
├── app.py                              # Main 10-tab Streamlit application
├── generate_final_table.py             # Top-level benchmark comparison generator
├── fire_smoke_detection_user.py        # Reference Colab training & exploration script
├── requirements.txt                    # Python package dependencies
├── .gitignore                          # Git exclusion rules
├── README.md                           # Project documentation
├── data.yaml                           # Full dataset YAML config
├── data_optimized.yaml                 # Optimized dataset YAML config
├── data_reduced.yaml                   # Reduced dataset YAML config
├── data_finetuned.yaml                 # Fine-tuned dataset YAML config
├── data/
│   ├── dataset_optimized/              # Optimized YOLO dataset & sample test images
│   ├── dataset_reduced/                # Balanced CPU-friendly split
│   └── dataset_finetuned/              # Fine-tuning dataset split
├── weights/                            # Trained YOLO .pt checkpoints
├── scripts/                            # Training, evaluation, comparison & detection scripts
├── results/                            # Benchmark CSV/XLSX files, charts, logs & reports
├── outputs/                            # Annotated prediction outputs
└── IEEE PAPER/                         # Project IEEE research paper document
```

---

## 📸 Screenshots & Visual Outputs

Sample detection outputs and model comparison charts included in this repository:

### Model Comparison Benchmark Plot
![Optimized Model Comparison](results/optimized_model_comparison.png)

### Sample Fire & Smoke Detections
| Sample Prediction 1 | Sample Prediction 2 |
|:---:|:---:|
| ![Sample Detection 1](outputs/demo/annotated_20261026_201609_6.jpg) | ![Sample Detection 2](outputs/demo/annotated_20261026_201736_6.jpg) |

---

## 🔮 Future Enhancements

- **Browser-Native WebRTC Streaming:** Integrate `streamlit-webrtc` for cloud-hosted live camera inference.
- **Alert & Notification Pipeline:** Add automated email, SMS, or webhook alerts (e.g., Twilio / Telegram) when sustained fire or smoke detections cross a threshold.
- **Edge Deployment & Quantization:** Export best-performing weights (`YOLOv8` / `YOLO11`) to **ONNX** or **TensorRT** for deployment on Raspberry Pi, Jetson Nano, or CCTV edge NVRs.
- **Temporal Multi-Frame Confirmation:** Reduce transient false positives in video streams using multi-frame optical flow and persistence tracking.
=======
# Fire-Smoke-Detection
>>>>>>> 10129477428f869e1801cdcd275518fa6485a62c
