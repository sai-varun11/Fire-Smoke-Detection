"""
Unified training script for all supported YOLO models on Fire and Smoke Dataset.
Supports: YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLOv12, YOLO26.
Gracefully diagnoses and records unsupported/failed models (YOLOv6, YOLOv7, YOLOv13).
"""

import os
import sys
import time
import json
import shutil
import argparse
from pathlib import Path
import torch
torch.set_num_threads(4)
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
WEIGHTS_DIR = BASE_DIR / "weights"
RUNS_DIR = BASE_DIR / "runs" / "detect"
RESULTS_DIR = BASE_DIR / "results"

# Model family definitions and corresponding default pretrained weights
MODEL_REGISTRY = {
    "yolov5": {
        "display_name": "YOLOv5",
        "weight_file": "yolov5nu.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv5u"
    },
    "yolov6": {
        "display_name": "YOLOv6",
        "weight_file": "yolov6s.pt",
        "supported": False,
        "framework": "Meituan YOLOv6",
        "reason": "Requires separate Meituan YOLOv6 custom repository and dependencies; not supported in standard Ultralytics engine."
    },
    "yolov7": {
        "display_name": "YOLOv7",
        "weight_file": "yolov7.pt",
        "supported": False,
        "framework": "Official YOLOv7",
        "reason": "Requires standalone WongKinYiu/yolov7 repository and legacy PyTorch scripts; not natively supported in Ultralytics engine."
    },
    "yolov8": {
        "display_name": "YOLOv8",
        "weight_file": "yolov8n.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv8"
    },
    "yolov9": {
        "display_name": "YOLOv9",
        "weight_file": "yolov9t.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv9"
    },
    "yolov10": {
        "display_name": "YOLOv10",
        "weight_file": "yolov10n.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv10"
    },
    "yolo11": {
        "display_name": "YOLO11",
        "weight_file": "yolo11n.pt",
        "supported": True,
        "framework": "Ultralytics YOLO11"
    },
    "yolov11": {
        "display_name": "YOLO11",
        "weight_file": "yolo11n.pt",
        "supported": True,
        "framework": "Ultralytics YOLO11"
    },
    "yolo12": {
        "display_name": "YOLOv12",
        "weight_file": "yolo12n.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv12"
    },
    "yolov12": {
        "display_name": "YOLOv12",
        "weight_file": "yolo12n.pt",
        "supported": True,
        "framework": "Ultralytics YOLOv12"
    },
    "yolov13": {
        "display_name": "YOLOv13",
        "weight_file": "yolov13n.pt",
        "supported": False,
        "framework": "N/A",
        "reason": "YOLOv13 has no official release or published model weights."
    },
    "yolo26": {
        "display_name": "YOLO26",
        "weight_file": "yolo26n.pt",
        "supported": True,
        "framework": "Ultralytics YOLO26"
    },
    "yolov26": {
        "display_name": "YOLO26",
        "weight_file": "yolo26n.pt",
        "supported": True,
        "framework": "Ultralytics YOLO26"
    }
}

def train_model(
    model_key,
    data_yaml=None,
    epochs=50,
    batch=16,
    imgsz=640,
    device="cpu",
    resume=False
):
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    norm_key = model_key.lower().replace("-", "").replace("_", "")
    info = MODEL_REGISTRY.get(norm_key)

    if not info:
        print(f"Error: Unknown model '{model_key}'.")
        return {"status": "Error", "reason": f"Unknown model identifier '{model_key}'"}

    display_name = info["display_name"]
    print(f"\n=======================================================")
    print(f"Preparing Training for: {display_name} ({info['framework']})")
    print(f"=======================================================")

    if not info.get("supported", False):
        reason = info.get("reason", "Unsupported model architecture")
        print(f"Model {display_name} is marked as UNSUPPORTED: {reason}")
        record = {
            "model": display_name,
            "status": "Unsupported",
            "completed_epochs": 0,
            "requested_epochs": epochs,
            "training_time_seconds": 0.0,
            "reason": reason
        }
        with open(RESULTS_DIR / f"{norm_key}_train.json", "w") as f:
            json.dump(record, f, indent=4)
        return record

    if data_yaml is None:
        data_yaml = str(BASE_DIR / "data_reduced.yaml")

    run_name = f"train_{norm_key}"
    run_dir = RUNS_DIR / run_name
    best_weight_dest = WEIGHTS_DIR / f"{norm_key}_best.pt"
    last_weight = run_dir / "weights" / "last.pt"

    # Pretrained weights resolution
    weight_file = info["weight_file"]
    weight_path = WEIGHTS_DIR / weight_file
    if not weight_path.exists():
        weight_path = weight_file  # Ultralytics will auto-download if possible

    # Check resume capability
    if resume and last_weight.exists():
        print(f"Resuming previous incomplete run from: {last_weight}")
        model = YOLO(str(last_weight))
        train_args = {"resume": True}
    else:
        print(f"Loading base weights: {weight_path}")
        try:
            model = YOLO(str(weight_path))
        except Exception as e:
            err = f"Failed to initialize model {display_name}: {e}"
            print(err)
            record = {
                "model": display_name,
                "status": "Failed",
                "completed_epochs": 0,
                "requested_epochs": epochs,
                "training_time_seconds": 0.0,
                "reason": err
            }
            with open(RESULTS_DIR / f"{norm_key}_train.json", "w") as f:
                json.dump(record, f, indent=4)
            return record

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
            "workers": 0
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
        print(f"Training of {display_name} failed: {error_msg}")

    # Verify best checkpoint
    run_best = run_dir / "weights" / "best.pt"
    if run_best.exists():
        shutil.copy2(run_best, best_weight_dest)
        print(f"Saved best weights for {display_name} to: {best_weight_dest}")

    # Read completed epochs from results.csv
    results_csv = run_dir / "results.csv"
    completed_epochs = 0
    if results_csv.exists():
        with open(results_csv, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
            if len(lines) > 1:
                completed_epochs = len(lines) - 1

    summary = {
        "model": display_name,
        "key": norm_key,
        "framework": info["framework"],
        "status": status,
        "completed_epochs": completed_epochs,
        "requested_epochs": epochs,
        "training_time_seconds": round(training_time, 2),
        "best_checkpoint": str(best_weight_dest) if best_weight_dest.exists() else None,
        "run_dir": str(run_dir),
        "data_yaml": str(data_yaml),
        "reason": error_msg
    }

    summary_file = RESULTS_DIR / f"{norm_key}_train.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Training summary for {display_name} written to {summary_file}")
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train any supported YOLO model")
    parser.add_argument("--model", type=str, required=True, help="Model family (yolov5, yolov8, etc.)")
    parser.add_argument("--data", type=str, default=str(BASE_DIR / "data_reduced.yaml"), help="Data YAML")
    parser.add_argument("--epochs", type=int, default=50, help="Epoch count")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    parser.add_argument("--resume", action="store_true", help="Resume run")
    args = parser.parse_args()

    train_model(
        model_key=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        resume=args.resume
    )
