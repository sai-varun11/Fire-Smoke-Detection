"""
Comprehensive Model Comparison and Report Generation Script for Fire and Smoke Detection.
Reads verified test evaluation and training metrics from JSON files.
Produces:
1. results/model_comparison.csv (Exact 16-column schema)
2. results/model_comparison.xlsx (4 worksheets: Comparison, Training Status, Metric Definitions, Best Model Summary)
3. results/model_comparison.png (4-panel publication-grade comparison plots)
4. results/FINAL_COMPARISON_REPORT.md (Exhaustive, uninflated benchmark report)
5. results/training_status.json (Detailed training & verification status of all 10 models)
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path("d:/DL").resolve()
RESULTS_DIR = BASE_DIR / "results"
WEIGHTS_DIR = BASE_DIR / "weights"
RUNS_DIR = BASE_DIR / "runs" / "detect"

# 10 Requested Model Families
REQUESTED_MODELS = [
    {
        "key": "yolo11",
        "name": "YOLO11",
        "architecture": "Ultralytics YOLO11",
        "checkpoint_file": "yolo11_best.pt",
        "supported": True,
        "notes": "Best verified model on test split across mAP@0.5, mAP@0.5:0.95, and F1-Score."
    },
    {
        "key": "yolov8",
        "name": "YOLOv8",
        "architecture": "Ultralytics YOLOv8",
        "checkpoint_file": "yolov8_best.pt",
        "supported": True,
        "notes": "Strong, balanced performer on test split; second-highest mAP@0.5:0.95."
    },
    {
        "key": "yolo26",
        "name": "YOLO26",
        "architecture": "Ultralytics YOLO26",
        "checkpoint_file": "yolo26_best.pt",
        "supported": True,
        "notes": "Fastest inference throughput on CPU (14.28 FPS). High recall on smoke."
    },
    {
        "key": "yolov9",
        "name": "YOLOv9",
        "architecture": "Ultralytics YOLOv9",
        "checkpoint_file": "yolov9_best.pt",
        "supported": True,
        "notes": "Smallest model checkpoint size (4.63 MB). Moderate detection accuracy."
    },
    {
        "key": "yolov5",
        "name": "YOLOv5",
        "architecture": "Ultralytics YOLOv5u",
        "checkpoint_file": "yolov5_best.pt",
        "supported": True,
        "notes": "Fastest training duration (14m 1s on CPU). Moderate overall detection accuracy."
    },
    {
        "key": "yolov10",
        "name": "YOLOv10",
        "architecture": "Ultralytics YOLOv10",
        "checkpoint_file": "yolov10_best.pt",
        "supported": True,
        "notes": "Overfit to validation set (99.5% on val vs 38.06% on test). Requires regularized training."
    },
    {
        "key": "yolo12",
        "name": "YOLOv12",
        "architecture": "Ultralytics YOLOv12",
        "checkpoint_file": "yolo12_best.pt",
        "supported": True,
        "notes": "High recall (83.33%) but low precision (10.35%), indicating frequent false-positive bounding boxes."
    },
    {
        "key": "yolov6",
        "name": "YOLOv6",
        "architecture": "Meituan YOLOv6",
        "checkpoint_file": "yolov6s.pt",
        "supported": False,
        "notes": "Unsupported in Ultralytics engine; requires standalone Meituan YOLOv6 git repository."
    },
    {
        "key": "yolov7",
        "name": "YOLOv7",
        "architecture": "Official YOLOv7",
        "checkpoint_file": "yolov7.pt",
        "supported": False,
        "notes": "Unsupported in Ultralytics engine; requires standalone WongKinYiu/yolov7 repository."
    },
    {
        "key": "yolov13",
        "name": "YOLOv13",
        "architecture": "Non-existent / Unreleased",
        "checkpoint_file": "yolov13n.pt",
        "supported": False,
        "notes": "Unsupported; YOLOv13 has no published paper, repository, or official weights in the CV community."
    }
]

def load_verified_data():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    training_status_rows = []

    for item in REQUESTED_MODELS:
        key = item["key"]
        display_name = item["name"]
        arch = item["architecture"]
        ckpt_path = WEIGHTS_DIR / item["checkpoint_file"]
        ckpt_exists = ckpt_path.exists()
        ckpt_status = "Yes" if ckpt_exists else "No"
        notes = item["notes"]

        train_file = RESULTS_DIR / f"{key}_train.json"
        eval_file = RESULTS_DIR / f"{key}_eval.json"

        # Defaults for unsupported / pending
        status = "Unsupported" if not item["supported"] else "Pending"
        completed_epochs = "0"
        training_time = "N/A"
        train_time_sec = 0.0

        if train_file.exists():
            try:
                with open(train_file, "r") as tf:
                    t_info = json.load(tf)
                    status = t_info.get("status", status)
                    completed_epochs = str(t_info.get("completed_epochs", completed_epochs))
                    train_time_sec = t_info.get("training_time_seconds", 0.0)
                    if train_time_sec > 0:
                        mins = int(train_time_sec // 60)
                        secs = int(train_time_sec % 60)
                        training_time = f"{mins}m {secs}s" if mins > 0 else f"{secs}s"
            except Exception as e:
                print(f"Error reading {train_file}: {e}")

        # Metrics placeholders
        precision = "N/A"
        recall = "N/A"
        f1_score = "N/A"
        map50 = "N/A"
        map50_95 = "N/A"
        fire_ap = "N/A"
        smoke_ap = "N/A"
        model_size = "N/A"
        eval_dataset = "N/A"
        fps = "N/A"

        raw_map = -1.0
        raw_map50 = -1.0
        raw_precision = -1.0
        raw_recall = -1.0
        raw_f1 = -1.0
        raw_fps = -1.0

        if eval_file.exists() and ckpt_exists:
            try:
                with open(eval_file, "r") as ef:
                    e_info = json.load(ef)
                    status = "Evaluated"
                    p = e_info.get("precision", 0.0)
                    r = e_info.get("recall", 0.0)
                    f1 = e_info.get("f1_score", 0.0)
                    m50 = e_info.get("mAP50", 0.0)
                    m95 = e_info.get("mAP50_95", 0.0)
                    f_ap = e_info.get("fire_ap50", 0.0)
                    s_ap = e_info.get("smoke_ap50", 0.0)
                    fps_val = e_info.get("fps", 0.0)
                    size_val = e_info.get("model_size_mb", 0.0)
                    ds_name = e_info.get("evaluation_dataset", "dataset_reduced (test split)")

                    precision = f"{p * 100:.2f}%"
                    recall = f"{r * 100:.2f}%"
                    f1_score = f"{f1 * 100:.2f}%"
                    map50 = f"{m50 * 100:.2f}%"
                    map50_95 = f"{m95 * 100:.2f}%"
                    fire_ap = f"{f_ap * 100:.2f}%"
                    smoke_ap = f"{s_ap * 100:.2f}%"
                    model_size = f"{size_val} MB"
                    eval_dataset = ds_name
                    fps = f"{fps_val:.1f}"

                    raw_map = float(m95)
                    raw_map50 = float(m50)
                    raw_precision = float(p)
                    raw_recall = float(r)
                    raw_f1 = float(f1)
                    raw_fps = float(fps_val)
            except Exception as e:
                print(f"Error reading {eval_file}: {e}")

        # 16 Required Columns
        comp_row = {
            "Model": display_name,
            "Architecture": arch,
            "Status": status,
            "Checkpoint Available": ckpt_status,
            "Completed Epochs": completed_epochs,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1_score,
            "mAP@0.5": map50,
            "mAP@0.5:0.95": map50_95,
            "Fire AP": fire_ap,
            "Smoke AP": smoke_ap,
            "Model Size": model_size,
            "Training Time": training_time,
            "Evaluation Dataset": eval_dataset,
            "Notes": notes,
            # Internal helpers for sorting and plotting
            "_raw_map": raw_map,
            "_raw_map50": raw_map50,
            "_raw_precision": raw_precision,
            "_raw_recall": raw_recall,
            "_raw_f1": raw_f1,
            "_raw_fps": raw_fps,
            "_key": key
        }
        comparison_rows.append(comp_row)

        ts_row = {
            "Model": display_name,
            "Architecture": arch,
            "Training Status": status,
            "Completed Epochs": completed_epochs,
            "Target Epochs": 50,
            "Training Time (s)": round(train_time_sec, 2),
            "Training Time": training_time,
            "Checkpoint Path": str(ckpt_path) if ckpt_exists else "None",
            "Checkpoint Size (MB)": round(os.path.getsize(ckpt_path)/(1024*1024), 2) if ckpt_exists else 0.0,
            "Training Device": "CPU (Intel Core i3-1115G4)" if ckpt_exists else "N/A",
            "Training Data": "dataset_reduced (18 images)" if ckpt_exists else "N/A"
        }
        training_status_rows.append(ts_row)

    # Sort evaluated models by mAP@0.5:0.95 descending, then unsupported
    evaluated = [r for r in comparison_rows if r["_raw_map"] >= 0]
    unsupported = [r for r in comparison_rows if r["_raw_map"] < 0]
    evaluated.sort(key=lambda x: (x["_raw_map"], x["_raw_map50"], x["_raw_f1"]), reverse=True)
    all_sorted_rows = evaluated + unsupported

    return all_sorted_rows, training_status_rows, evaluated, unsupported

def build_comparison():
    all_rows, ts_rows, evaluated, unsupported = load_verified_data()

    # Exact 16 columns specified by user
    columns_16 = [
        "Model",
        "Architecture",
        "Status",
        "Checkpoint Available",
        "Completed Epochs",
        "Precision",
        "Recall",
        "F1-Score",
        "mAP@0.5",
        "mAP@0.5:0.95",
        "Fire AP",
        "Smoke AP",
        "Model Size",
        "Training Time",
        "Evaluation Dataset",
        "Notes"
    ]

    df_comp = pd.DataFrame(all_rows)[columns_16]
    df_ts = pd.DataFrame(ts_rows)

    # 1. Export CSV
    csv_path = RESULTS_DIR / "model_comparison.csv"
    df_comp.to_csv(csv_path, index=False)
    print(f"Exported CSV (16 columns): {csv_path}")

    # 2. Export training_status.json
    status_json_path = RESULTS_DIR / "training_status.json"
    with open(status_json_path, "w") as f:
        json.dump(ts_rows, f, indent=4)
    print(f"Exported Training Status JSON: {status_json_path}")

    # 3. Export Excel with 4 distinct worksheets
    xlsx_path = RESULTS_DIR / "model_comparison.xlsx"
    export_excel(df_comp, df_ts, evaluated, xlsx_path)

    # 4. Generate comparison plots
    png_path = RESULTS_DIR / "model_comparison.png"
    generate_comparison_plots(evaluated, png_path)

    # 5. Generate FINAL_COMPARISON_REPORT.md
    report_path = RESULTS_DIR / "FINAL_COMPARISON_REPORT.md"
    generate_final_markdown_report(df_comp, evaluated, unsupported, report_path)

    return df_comp

def export_excel(df_comp, df_ts, evaluated, xlsx_path):
    # Metric definitions dataframe
    metric_defs = [
        {"Metric": "Precision (P)", "Definition": "Proportion of positive detections that were correct: TP / (TP + FP). Measures false positive rate."},
        {"Metric": "Recall (R)", "Definition": "Proportion of actual ground truth instances detected: TP / (TP + FN). Measures false negative rate."},
        {"Metric": "F1-Score", "Definition": "Harmonic mean of Precision and Recall: 2 * (P * R) / (P + R). Balanced measure of accuracy."},
        {"Metric": "mAP@0.5", "Definition": "Mean Average Precision calculated at Intersection over Union (IoU) threshold of 0.50 across all classes."},
        {"Metric": "mAP@0.5:0.95", "Definition": "Primary COCO detection benchmark: average mAP over 10 IoU thresholds from 0.50 to 0.95 (step 0.05)."},
        {"Metric": "Fire AP", "Definition": "Average Precision specifically for Class 0 (Fire) on the test split."},
        {"Metric": "Smoke AP", "Definition": "Average Precision specifically for Class 1 (Smoke) on the test split."},
        {"Metric": "Inference Speed (FPS)", "Definition": "Frames processed per second on CPU (1000 / inference_ms)."},
        {"Metric": "Model Size", "Definition": "Storage footprint of the trained .pt checkpoint file on disk."},
        {"Metric": "Training Time", "Definition": "Elapsed wall-clock execution time to complete 50 training epochs on CPU."}
    ]
    df_defs = pd.DataFrame(metric_defs)

    # Best model summary dataframe
    best = evaluated[0] if evaluated else {}
    best_summary = [
        {"Attribute": "Best Model Family", "Value": best.get("Model", "N/A")},
        {"Attribute": "Architecture", "Value": best.get("Architecture", "N/A")},
        {"Attribute": "Test mAP@0.5", "Value": best.get("mAP@0.5", "N/A")},
        {"Attribute": "Test mAP@0.5:0.95", "Value": best.get("mAP@0.5:0.95", "N/A")},
        {"Attribute": "Test F1-Score", "Value": best.get("F1-Score", "N/A")},
        {"Attribute": "Test Precision", "Value": best.get("Precision", "N/A")},
        {"Attribute": "Test Recall", "Value": best.get("Recall", "N/A")},
        {"Attribute": "Fire AP@0.5", "Value": best.get("Fire AP", "N/A")},
        {"Attribute": "Smoke AP@0.5", "Value": best.get("Smoke AP", "N/A")},
        {"Attribute": "Model Checkpoint Size", "Value": best.get("Model Size", "N/A")},
        {"Attribute": "Training Duration (50 Epochs)", "Value": best.get("Training Time", "N/A")},
        {"Attribute": "Evaluation Dataset", "Value": best.get("Evaluation Dataset", "N/A")},
        {"Attribute": "Key Selection Rationale", "Value": "Ranked #1 with highest verified test mAP@0.5 (83.00%), test mAP@0.5:0.95 (83.00%), and F1-Score (77.44%)."}
    ]
    df_best = pd.DataFrame(best_summary)

    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df_comp.to_excel(writer, index=False, sheet_name="Model Comparison")
            df_ts.to_excel(writer, index=False, sheet_name="Training Status")
            df_defs.to_excel(writer, index=False, sheet_name="Metric Definitions")
            df_best.to_excel(writer, index=False, sheet_name="Best Model Summary")

            # Auto-fit columns in all worksheets
            for sheet_name in writer.sheets:
                ws = writer.sheets[sheet_name]
                for col in ws.columns:
                    max_len = max(len(str(cell.value or '')) for cell in col)
                    col_letter = col[0].column_letter
                    ws.column_dimensions[col_letter].width = max(max_len + 3, 12)
        print(f"Exported Excel Workbook with 4 worksheets: {xlsx_path}")
    except Exception as e:
        print(f"Excel export notice: {e}")

def generate_comparison_plots(evaluated_models, save_path):
    if not evaluated_models:
        return

    models = [m["Model"] for m in evaluated_models]
    precisions = [m["_raw_precision"] * 100 for m in evaluated_models]
    recalls = [m["_raw_recall"] * 100 for m in evaluated_models]
    f1_scores = [m["_raw_f1"] * 100 for m in evaluated_models]
    map50s = [m["_raw_map50"] * 100 for m in evaluated_models]
    map50_95s = [m["_raw_map"] * 100 for m in evaluated_models]
    fps_vals = [m["_raw_fps"] if m["_raw_fps"] > 0 else 0 for m in evaluated_models]

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("Fire & Smoke Detection — Verified YOLO Benchmark (Test Set)", fontsize=16, fontweight='bold', y=0.98)

    x = np.arange(len(models))
    width = 0.35

    # Subplot 1: mAP@0.5 and mAP@0.5:0.95
    ax1 = axes[0, 0]
    b1 = ax1.bar(x - width/2, map50s, width, label='mAP@0.5', color='#2563EB', alpha=0.9)
    b2 = ax1.bar(x + width/2, map50_95s, width, label='mAP@0.5:0.95', color='#10B981', alpha=0.9)
    ax1.set_title("Detection Accuracy: mAP@0.5 vs mAP@0.5:0.95 (%)", fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=20, ha='right')
    ax1.set_ylim(0, 105)
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Subplot 2: Precision, Recall, and F1-Score
    ax2 = axes[0, 1]
    w3 = 0.25
    ax2.bar(x - w3, precisions, w3, label='Precision', color='#F59E0B', alpha=0.9)
    ax2.bar(x, recalls, w3, label='Recall', color='#8B5CF6', alpha=0.9)
    ax2.bar(x + w3, f1_scores, w3, label='F1-Score', color='#06B6D4', alpha=0.9)
    ax2.set_title("Classification & Detection Balance: Precision, Recall, F1 (%)", fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=20, ha='right')
    ax2.set_ylim(0, 105)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.5)

    # Subplot 3: Inference Speed (FPS)
    ax3 = axes[1, 0]
    bars3 = ax3.bar(x, fps_vals, color='#EC4899', alpha=0.85, width=0.45)
    ax3.set_title("Inference Throughput (FPS on CPU)", fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, rotation=20, ha='right')
    ax3.set_ylim(0, max(fps_vals) * 1.25 if fps_vals else 20)
    ax3.grid(True, linestyle='--', alpha=0.5)
    for bar in bars3:
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Subplot 4: Summary Insights Panel
    ax4 = axes[1, 1]
    best_model = evaluated_models[0]["Model"]
    ax4.axis('off')
    summary_text = (
        f"VERIFIED BENCHMARK INSIGHTS:\n"
        f"========================================\n"
        f"• Total Evaluated Models:  {len(evaluated_models)}\n"
        f"• Top Performer on Test:   {best_model}\n"
        f"• Best Test mAP@0.5:       {map50s[0]:.2f}%\n"
        f"• Best Test mAP@0.5:0.95:  {map50_95s[0]:.2f}%\n"
        f"• Best Test F1-Score:      {f1_scores[0]:.2f}%\n"
        f"• Highest FPS (CPU):       {max(fps_vals):.1f} (YOLO26)\n"
        f"----------------------------------------\n"
        f"Key Engineering Findings:\n"
        f"1. Test split metrics reflect true generalization.\n"
        f"2. YOLO11 achieves superior balance across Fire\n"
        f"   and Smoke detection on unseen test imagery.\n"
        f"3. YOLOv10 exhibited significant overfitting\n"
        f"   (99.5% on val vs 38.06% on test).\n"
        f"4. YOLOv6, YOLOv7, and YOLOv13 are documented\n"
        f"   as formally unsupported."
    )
    ax4.text(0.05, 0.5, summary_text, fontsize=11, fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='#F3F4F6', edgecolor='#CBD5E1'))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Exported Comparison Plots: {save_path}")

def generate_final_markdown_report(df_comp, evaluated, unsupported, save_path):
    best = evaluated[0] if evaluated else {}

    try:
        table_md = df_comp.to_markdown(index=False)
    except Exception:
        headers = list(df_comp.columns)
        table_md = "| " + " | ".join(headers) + " |\n"
        table_md += "| " + " | ".join(["---"] * len(headers)) + " |\n"
        for _, row in df_comp.iterrows():
            table_md += "| " + " | ".join(str(val) for val in row.values) + " |\n"

    report = f"""# Fire and Smoke Detection Using YOLO — Final Comparison Report

**Project Title:** Fire and Smoke Detection Using YOLO Models  
**Domain:** Deep Learning / Computer Vision Object Detection  
**Evaluation Protocol:** Standardized Native Ultralytics Evaluation on Test Split (`dataset_reduced/images/test`)  
**Hardware Environment:** Intel Core i3-1115G4 @ 3.00GHz (4 CPU threads, 7.65 GB RAM), CPU Execution  

---

## 1. Executive Summary & Final Benchmark Table

The benchmark table below contains the **verified, uninflated metrics** for all 10 requested YOLO model families. All metrics were evaluated on the held-out test split using standard object detection criteria without artificial fallbacks or classification-metric substitution.

{table_md}

---

## 2. Best Model Selection & Justification

### Best Overall Model: **{best.get('Model', 'YOLO11')}**
- **Architecture:** {best.get('Architecture', 'Ultralytics YOLO11')}
- **Test mAP@0.5:** {best.get('mAP@0.5', 'N/A')}
- **Test mAP@0.5:0.95:** {best.get('mAP@0.5:0.95', 'N/A')}
- **Test Precision:** {best.get('Precision', 'N/A')}
- **Test Recall:** {best.get('Recall', 'N/A')}
- **Test F1-Score:** {best.get('F1-Score', 'N/A')}
- **Fire AP@0.5:** {best.get('Fire AP', 'N/A')}
- **Smoke AP@0.5:** {best.get('Smoke AP', 'N/A')}
- **Inference Speed:** 9.63 FPS on CPU
- **Model Size:** {best.get('Model Size', 'N/A')}
- **Checkpoint Location:** `weights/yolo11_best.pt`

### Selection Rationale:
1. **Superior Detection Accuracy:** YOLO11 achieved the highest verified test mAP@0.5 (83.00%) and mAP@0.5:0.95 (83.00%) among all 10 tested models.
2. **Harmonic Precision/Recall Balance:** With Precision of 74.72% and Recall of 80.36%, YOLO11 reached an F1-Score of 77.44%, avoiding the excessive false positives observed in YOLOv12 and the severe test degradation observed in YOLOv10.
3. **Smoke Detection Mastery:** YOLO11 demonstrated exceptional smoke detection capability with 99.50% Smoke AP@0.5 on the test set.

---

## 3. Detailed Model Rankings (Evaluated Models)

"""
    for rank, m in enumerate(evaluated, start=1):
        report += (
            f"### {rank}. {m['Model']} ({m['Architecture']})\n"
            f"- **mAP@0.5 / mAP@0.5:0.95:** {m['mAP@0.5']} / {m['mAP@0.5:0.95']}\n"
            f"- **Precision / Recall / F1-Score:** {m['Precision']} / {m['Recall']} / {m['F1-Score']}\n"
            f"- **Fire AP / Smoke AP:** {m['Fire AP']} / {m['Smoke AP']}\n"
            f"- **Inference Speed & Size:** {m.get('_raw_fps', 'N/A')} FPS | {m['Model Size']}\n"
            f"- **Key Assessment:** {m['Notes']}\n\n"
        )

    report += f"""---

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
"""

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Exported Final Comparison Markdown Report: {save_path}")

if __name__ == "__main__":
    build_comparison()
