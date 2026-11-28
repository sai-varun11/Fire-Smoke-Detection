"""
Live Demonstration Evaluation Script for Fire & Smoke YOLO Models.
Runs native Ultralytics evaluation on legitimate labeled test data.
Saves outputs and confusion matrices to results/demo_evaluation/.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
RESULTS_DIR = BASE_DIR / "results"
DEMO_EVAL_DIR = RESULTS_DIR / "demo_evaluation"
WEIGHTS_DIR = BASE_DIR / "weights"

def run_demo_evaluation(checkpoint_path, data_yaml=None, split="test", imgsz=640, device="cpu"):
    DEMO_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Resolve data YAML
    if data_yaml is None or not Path(data_yaml).exists():
        candidates = [
            BASE_DIR / "data_optimized.yaml",
            BASE_DIR / "data_reduced.yaml",
            BASE_DIR / "data.yaml"
        ]
        for c in candidates:
            if c.exists():
                data_yaml = str(c)
                break

    if not data_yaml or not Path(data_yaml).exists():
        return {
            "success": False,
            "error": "No valid labeled dataset configuration YAML found. Evaluation cannot proceed without ground-truth labels."
        }

    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        return {
            "success": False,
            "error": f"Model checkpoint not found at: {checkpoint_path}"
        }

    model_name = ckpt.stem
    print(f"\n==========================================")
    print(f"Running Faculty Demo Evaluation: {model_name}")
    print(f"Checkpoint: {ckpt.name}")
    print(f"Data:       {data_yaml} ({split} split)")
    print(f"==========================================")

    t0 = time.time()
    try:
        model = YOLO(str(ckpt))
        metrics = model.val(
            data=str(data_yaml),
            split=split,
            imgsz=imgsz,
            device=device,
            project=str(DEMO_EVAL_DIR),
            name=f"eval_{model_name}",
            exist_ok=True,
            verbose=False
        )
        elapsed_sec = round(time.time() - t0, 2)
    except Exception as e:
        return {
            "success": False,
            "error": f"Evaluation failed during execution: {e}"
        }

    # Extract metrics safely
    precision = float(metrics.box.mp) if hasattr(metrics.box, "mp") else 0.0
    recall = float(metrics.box.mr) if hasattr(metrics.box, "mr") else 0.0
    map50 = float(metrics.box.map50) if hasattr(metrics.box, "map50") else 0.0
    map50_95 = float(metrics.box.map) if hasattr(metrics.box, "map") else 0.0

    # Legitimate F1-Score
    f1_score = round((2.0 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0

    # Per-class AP (class 0: fire, class 1: smoke)
    fire_ap50 = 0.0
    smoke_ap50 = 0.0
    try:
        if hasattr(metrics.box, "class_result"):
            c0 = metrics.box.class_result(0)
            if len(c0) >= 4:
                fire_ap50 = float(c0[2])
            c1 = metrics.box.class_result(1)
            if len(c1) >= 4:
                smoke_ap50 = float(c1[2])
    except Exception as e:
        print(f"Per-class notice: {e}")

    inference_ms = metrics.speed.get("inference", 0.0) if hasattr(metrics, "speed") else 0.0
    fps = round(1000.0 / inference_ms, 2) if inference_ms > 0 else 0.0
    model_size_mb = round(os.path.getsize(ckpt) / (1024 * 1024), 2)

    # Check for confusion matrix image
    eval_run_dir = DEMO_EVAL_DIR / f"eval_{model_name}"
    cm_path = eval_run_dir / "confusion_matrix.png"
    cm_exists = cm_path.exists()

    eval_result = {
        "success": True,
        "model_name": model_name,
        "checkpoint": str(ckpt),
        "split": split,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": f1_score,
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "fire_ap50": round(fire_ap50, 4),
        "smoke_ap50": round(smoke_ap50, 4),
        "inference_ms": round(inference_ms, 2),
        "fps": fps,
        "model_size_mb": model_size_mb,
        "evaluation_duration_seconds": elapsed_sec,
        "confusion_matrix_path": str(cm_path) if cm_exists else None,
        "data_yaml": str(data_yaml)
    }

    out_json = DEMO_EVAL_DIR / f"{model_name}_summary.json"
    with open(out_json, "w") as f:
        json.dump(eval_result, f, indent=4)
    print(f"Demo evaluation summary saved to: {out_json}")

    return eval_result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Live Demo Evaluation")
    parser.add_argument("--weights", type=str, default="weights/yolo11_best.pt", help="Checkpoint path")
    parser.add_argument("--data", type=str, default=None, help="Data YAML path")
    parser.add_argument("--split", type=str, default="test", help="Split (test or val)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    args = parser.parse_args()

    res = run_demo_evaluation(
        checkpoint_path=args.weights,
        data_yaml=args.data,
        split=args.split,
        device=args.device
    )
    print(json.dumps(res, indent=2))
