"""
Optimization Training Orchestrator for YOLO Models on Fire and Smoke Detection.
Supports: YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLOv12, YOLO26.
Records Unsupported models: YOLOv6, YOLOv7, YOLOv13.
Saves runs to: runs/optimized/<model_key>/
Saves best weights to: weights/optimized_<model_key>_best.pt (preserves original weights).
Evaluates on both validation and held-out test splits.
"""

import os
import sys
import time
import json
import shutil
import argparse
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
WEIGHTS_DIR = BASE_DIR / "weights"
RUNS_OPTIMIZED_DIR = BASE_DIR / "runs" / "optimized"
RESULTS_DIR = BASE_DIR / "results"
DATA_YAML = BASE_DIR / "data_optimized.yaml"

MODEL_REGISTRY = {
    "yolo11": {
        "display_name": "YOLO11",
        "weight_file": "yolo11n.pt",
        "supported": True,
        "framework": "Ultralytics YOLO11",
        "lr0": 0.005,
        "lrf": 0.01,
        "weight_decay": 0.0005
    },
    "yolov8": {
        "display_name": "YOLOv8",
        "weight_file": "yolov8n.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv8",
        "lr0": 0.005,
        "lrf": 0.01,
        "weight_decay": 0.0005
    },
    "yolo26": {
        "display_name": "YOLO26",
        "weight_file": "yolo26n.pt",
        "supported": True,
        "framework": "Ultralytics YOLO26",
        "lr0": 0.005,
        "lrf": 0.01,
        "weight_decay": 0.0005
    },
    "yolov9": {
        "display_name": "YOLOv9",
        "weight_file": "yolov9t.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv9",
        "lr0": 0.003,
        "lrf": 0.01,
        "weight_decay": 0.0005
    },
    "yolov5": {
        "display_name": "YOLOv5",
        "weight_file": "yolov5nu.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv5u",
        "lr0": 0.005,
        "lrf": 0.01,
        "weight_decay": 0.0005
    },
    "yolov10": {
        "display_name": "YOLOv10",
        "weight_file": "yolov10n.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv10",
        "lr0": 0.003,
        "lrf": 0.01,
        "weight_decay": 0.001  # Increased regularization to combat overfitting
    },
    "yolo12": {
        "display_name": "YOLOv12",
        "weight_file": "yolo12n.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv12",
        "lr0": 0.003,
        "lrf": 0.01,
        "weight_decay": 0.0005
    },
    "yolov6": {
        "display_name": "YOLOv6",
        "weight_file": "yolov6s.pt",
        "supported": False,
        "framework": "Meituan YOLOv6",
        "reason": "Requires standalone Meituan YOLOv6 git repository and customized PyTorch build scripts; incompatible with standard Ultralytics engine."
    },
    "yolov7": {
        "display_name": "YOLOv7",
        "weight_file": "yolov7.pt",
        "supported": False,
        "framework": "Official YOLOv7",
        "reason": "Requires standalone WongKinYiu/yolov7 repository and legacy PyTorch scripts; incompatible with Ultralytics engine."
    },
    "yolov13": {
        "display_name": "YOLOv13",
        "weight_file": "yolov13n.pt",
        "supported": False,
        "framework": "Non-existent / Unreleased",
        "reason": "No official research paper, repository, or validated weights exist in the computer vision community."
    }
}

def train_and_evaluate_single_model(model_key, epochs=50, batch=8, imgsz=640, device="cpu"):
    info = MODEL_REGISTRY.get(model_key)
    if not info:
        print(f"Unknown model key: {model_key}")
        return None

    display_name = info["display_name"]
    print("\n" + "=" * 65)
    print(f"OPTIMIZATION RUN: {display_name} ({info['framework']})")
    print(f"Epochs: {epochs} | Batch: {batch} | Imgsz: {imgsz} | Device: {device}")
    print("=" * 65)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_OPTIMIZED_DIR.mkdir(parents=True, exist_ok=True)

    if not info.get("supported", False):
        print(f"Model {display_name} is marked as UNSUPPORTED: {info['reason']}")
        record = {
            "model": display_name,
            "key": model_key,
            "architecture": info["framework"],
            "status": "Unsupported",
            "completed_epochs": 0,
            "training_time_seconds": 0.0,
            "reason": info["reason"]
        }
        with open(RESULTS_DIR / f"optimized_{model_key}_train.json", "w") as f:
            json.dump(record, f, indent=4)
        return record

    run_dir = RUNS_OPTIMIZED_DIR / model_key
    dest_best_weight = WEIGHTS_DIR / f"optimized_{model_key}_best.pt"
    base_weight_path = WEIGHTS_DIR / info["weight_file"]
    if not base_weight_path.exists():
        base_weight_path = info["weight_file"]

    print(f"Initializing model from base weights: {base_weight_path}")
    model = YOLO(str(base_weight_path))

    # Controlled training hyperparameters
    train_args = {
        "data": str(DATA_YAML),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "project": str(RUNS_OPTIMIZED_DIR),
        "name": model_key,
        "exist_ok": True,
        "save": True,
        "verbose": False,
        "workers": 0,
        "lr0": info.get("lr0", 0.005),
        "lrf": info.get("lrf", 0.01),
        "weight_decay": info.get("weight_decay", 0.0005),
        "cos_lr": True,
        "fliplr": 0.5,
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.4,
        "mosaic": 0.8,
        "close_mosaic": 10
    }

    t0 = time.time()
    try:
        results = model.train(**train_args)
        training_time = time.time() - t0
        status = "Success"
        err_msg = None
    except Exception as e:
        training_time = time.time() - t0
        status = "Failed"
        err_msg = str(e)
        print(f"Training failed: {err_msg}")

    # Copy best weight safely
    run_best = run_dir / "weights" / "best.pt"
    if run_best.exists():
        shutil.copy2(run_best, dest_best_weight)
        print(f"Saved optimized best checkpoint to: {dest_best_weight}")
    elif (run_dir / "weights" / "last.pt").exists():
        shutil.copy2(run_dir / "weights" / "last.pt", dest_best_weight)

    # Read completed epochs from results.csv
    completed_epochs = epochs
    res_csv = run_dir / "results.csv"
    if res_csv.exists():
        with open(res_csv, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
            if len(lines) > 1:
                completed_epochs = len(lines) - 1

    train_summary = {
        "model": display_name,
        "key": model_key,
        "architecture": info["framework"],
        "status": status,
        "completed_epochs": completed_epochs,
        "training_time_seconds": round(training_time, 2),
        "best_checkpoint": str(dest_best_weight) if dest_best_weight.exists() else None,
        "run_dir": str(run_dir),
        "data_yaml": str(DATA_YAML),
        "reason": err_msg
    }
    with open(RESULTS_DIR / f"optimized_{model_key}_train.json", "w") as f:
        json.dump(train_summary, f, indent=4)

    # Standalone evaluation on validation and test split
    if dest_best_weight.exists():
        print(f"\n--- Evaluating Optimized {display_name} on Val & Test Splits ---")
        best_model = YOLO(str(dest_best_weight))

        # 1. Validation split
        val_metrics = best_model.val(data=str(DATA_YAML), split="val", imgsz=imgsz, device=device, verbose=False)
        val_map50 = float(val_metrics.box.map50) if hasattr(val_metrics.box, "map50") else 0.0
        val_map95 = float(val_metrics.box.map) if hasattr(val_metrics.box, "map") else 0.0
        val_p = float(val_metrics.box.mp) if hasattr(val_metrics.box, "mp") else 0.0
        val_r = float(val_metrics.box.mr) if hasattr(val_metrics.box, "mr") else 0.0

        # 2. Test split (unseen held-out benchmark)
        test_metrics = best_model.val(data=str(DATA_YAML), split="test", imgsz=imgsz, device=device, verbose=False)
        test_map50 = float(test_metrics.box.map50) if hasattr(test_metrics.box, "map50") else 0.0
        test_map95 = float(test_metrics.box.map) if hasattr(test_metrics.box, "map") else 0.0
        test_p = float(test_metrics.box.mp) if hasattr(test_metrics.box, "mp") else 0.0
        test_r = float(test_metrics.box.mr) if hasattr(test_metrics.box, "mr") else 0.0

        # Legitimate F1-Score on test
        test_f1 = (2.0 * test_p * test_r) / (test_p + test_r) if (test_p + test_r) > 0 else 0.0

        # Per-class AP on test split
        fire_ap50 = 0.0
        smoke_ap50 = 0.0
        if hasattr(test_metrics.box, "class_result"):
            c0 = test_metrics.box.class_result(0)
            if len(c0) >= 4:
                fire_ap50 = float(c0[2])
            c1 = test_metrics.box.class_result(1)
            if len(c1) >= 4:
                smoke_ap50 = float(c1[2])

        inference_ms = test_metrics.speed.get("inference", 0.0) if hasattr(test_metrics, "speed") else 0.0
        fps = round(1000.0 / inference_ms, 2) if inference_ms > 0 else 0.0
        size_mb = round(os.path.getsize(dest_best_weight) / (1024 * 1024), 2)

        target_achieved = "Achieved" if test_map50 >= 0.90 else "Not achieved"

        eval_summary = {
            "model_name": display_name,
            "key": model_key,
            "checkpoint": str(dest_best_weight),
            "val_mAP50": round(val_map50, 4),
            "val_mAP50_95": round(val_map95, 4),
            "val_precision": round(val_p, 4),
            "val_recall": round(val_r, 4),
            "test_mAP50": round(test_map50, 4),
            "test_mAP50_95": round(test_map95, 4),
            "test_precision": round(test_p, 4),
            "test_recall": round(test_r, 4),
            "test_f1_score": round(test_f1, 4),
            "fire_ap50": round(fire_ap50, 4),
            "smoke_ap50": round(smoke_ap50, 4),
            "inference_ms": round(inference_ms, 2),
            "fps": fps,
            "model_size_mb": size_mb,
            "target_achieved": target_achieved,
            "evaluation_dataset": "dataset_optimized (test split, 24 images)"
        }
        with open(RESULTS_DIR / f"optimized_{model_key}_eval.json", "w") as f:
            json.dump(eval_summary, f, indent=4)

        print(f">>> RESULTS FOR {display_name} <<<")
        print(f"Validation mAP@0.5:     {val_map50 * 100:.2f}%")
        print(f"Test mAP@0.5:           {test_map50 * 100:.2f}%")
        print(f"Test mAP@0.5:0.95:      {test_map95 * 100:.2f}%")
        print(f"Test Precision:         {test_p * 100:.2f}%")
        print(f"Test Recall:            {test_r * 100:.2f}%")
        print(f"Test F1-Score:          {test_f1 * 100:.2f}%")
        print(f"Fire AP@0.5:            {fire_ap50 * 100:.2f}%")
        print(f"Smoke AP@0.5:           {smoke_ap50 * 100:.2f}%")
        print(f"Target (>= 90% mAP50):  {target_achieved.upper()}")
        print("-" * 65)

    return train_summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train optimized YOLO models")
    parser.add_argument("--model", type=str, default="yolo11", help="Model key (yolo11, yolov8, etc., or all)")
    parser.add_argument("--epochs", type=int, default=50, help="Epoch count")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    args = parser.parse_args()

    if args.model == "all":
        for k in ["yolo11", "yolov8", "yolo26", "yolov9", "yolov5", "yolov10", "yolo12", "yolov6", "yolov7", "yolov13"]:
            train_and_evaluate_single_model(k, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)
    else:
        train_and_evaluate_single_model(args.model, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)
