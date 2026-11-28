"""
Training script for YOLOv8 on Fire and Smoke Dataset.
Supports resuming, custom data config, batch size, and epoch count.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
WEIGHTS_DIR = BASE_DIR / "weights"
RUNS_DIR = BASE_DIR / "runs" / "detect"
RESULTS_DIR = BASE_DIR / "results"

def train_yolov8(
    data_yaml=None,
    epochs=50,
    batch=16,
    imgsz=640,
    device="cpu",
    resume=False,
    pretrained_weights=None
):
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if data_yaml is None:
        data_yaml = str(BASE_DIR / "data_reduced.yaml")

    run_name = "train_yolov8"
    run_dir = RUNS_DIR / run_name
    best_weight_dest = WEIGHTS_DIR / "yolov8_best.pt"
    last_weight = run_dir / "weights" / "last.pt"

    print(f"=== Starting YOLOv8 Training ===")
    print(f"Data YAML: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch}")
    print(f"Image Size: {imgsz}")
    print(f"Device: {device}")

    # Check if run can be resumed
    if resume and last_weight.exists():
        print(f"Resuming incomplete run from {last_weight}")
        model = YOLO(str(last_weight))
        train_args = {"resume": True}
    else:
        if pretrained_weights and Path(pretrained_weights).exists():
            weight_path = str(pretrained_weights)
        elif (WEIGHTS_DIR / "yolov8n.pt").exists():
            weight_path = str(WEIGHTS_DIR / "yolov8n.pt")
        else:
            weight_path = "yolov8n.pt"

        print(f"Loading pretrained weights from: {weight_path}")
        model = YOLO(weight_path)
        train_args = {
            "data": str(data_yaml),
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "device": device,
            "project": str(RUNS_DIR),
            "name": run_name,
            "exist_ok": True,
            "save": True,
            "verbose": True,
            "workers": 2
        }

    start_time = time.time()
    try:
        results = model.train(**train_args)
        training_time = time.time() - start_time
        status = "Success"
        error_msg = None
    except Exception as e:
        training_time = time.time() - start_time
        status = "Failed"
        error_msg = str(e)
        print(f"Training failed: {error_msg}")
        return {"status": status, "error": error_msg, "training_time": training_time}

    # Verify best checkpoint
    run_best = run_dir / "weights" / "best.pt"
    if run_best.exists():
        import shutil
        shutil.copy2(run_best, best_weight_dest)
        print(f"Best weights saved to: {best_weight_dest}")

    # Read completed epochs from results.csv if present
    results_csv = run_dir / "results.csv"
    completed_epochs = epochs
    if results_csv.exists():
        with open(results_csv, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
            if len(lines) > 1:
                completed_epochs = len(lines) - 1

    summary = {
        "model": "YOLOv8",
        "weight_used": "yolov8n.pt",
        "status": status,
        "completed_epochs": completed_epochs,
        "requested_epochs": epochs,
        "training_time_seconds": round(training_time, 2),
        "best_checkpoint": str(best_weight_dest) if best_weight_dest.exists() else None,
        "run_dir": str(run_dir),
        "data_yaml": str(data_yaml)
    }

    summary_file = RESULTS_DIR / "yolov8_train.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Training summary written to {summary_file}")
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 for Fire and Smoke Detection")
    parser.add_argument("--data", type=str, default=str(BASE_DIR / "data_reduced.yaml"), help="Path to data YAML")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    parser.add_argument("--resume", action="store_true", help="Resume training")
    args = parser.parse_args()

    train_yolov8(
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        resume=args.resume
    )
