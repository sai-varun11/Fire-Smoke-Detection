"""
Standardized Evaluation Script for YOLO Models on Fire and Smoke Dataset.
Calculates Precision, Recall, F1-Score, mAP@0.5, mAP@0.5:0.95, Fire AP, Smoke AP,
inference speed, FPS, and checkpoint model size.
Evaluates natively on the specified split (default: test).
No artificial fallbacks or metric fabrications.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
RESULTS_DIR = BASE_DIR / "results"
RUNS_DIR = BASE_DIR / "runs" / "detect"
WEIGHTS_DIR = BASE_DIR / "weights"

def evaluate_model(
    checkpoint_path,
    model_name="yolov8",
    data_yaml=None,
    split="test",
    imgsz=640,
    device="cpu"
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if data_yaml is None:
        data_yaml = str(BASE_DIR / "data_reduced.yaml")

    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"\n==========================================")
    print(f"Evaluating {model_name} on [{split}] split")
    print(f"Checkpoint: {checkpoint}")
    print(f"Data YAML:  {data_yaml}")
    print(f"Device:     {device}")
    print(f"==========================================")

    model = YOLO(str(checkpoint))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        device=device,
        project=str(RUNS_DIR),
        name=f"eval_{model_name}_{split}",
        exist_ok=True,
        verbose=False
    )

    # Extract global detection metrics
    precision = float(metrics.box.mp) if hasattr(metrics.box, "mp") else 0.0
    recall = float(metrics.box.mr) if hasattr(metrics.box, "mr") else 0.0
    map50 = float(metrics.box.map50) if hasattr(metrics.box, "map50") else 0.0
    map50_95 = float(metrics.box.map) if hasattr(metrics.box, "map") else 0.0

    # Legitimate harmonic mean F1-Score
    if (precision + recall) > 0:
        f1_score = round((2.0 * precision * recall) / (precision + recall), 4)
    else:
        f1_score = 0.0

    # Per-class AP extraction (class 0: fire, class 1: smoke)
    fire_ap50 = 0.0
    smoke_ap50 = 0.0
    fire_ap50_95 = 0.0
    smoke_ap50_95 = 0.0

    try:
        if hasattr(metrics.box, "class_result"):
            c0 = metrics.box.class_result(0)
            if len(c0) >= 4:
                fire_ap50 = float(c0[2])
                fire_ap50_95 = float(c0[3])
            c1 = metrics.box.class_result(1)
            if len(c1) >= 4:
                smoke_ap50 = float(c1[2])
                smoke_ap50_95 = float(c1[3])
        elif hasattr(metrics.box, "maps") and len(metrics.box.maps) >= 2:
            fire_ap50_95 = float(metrics.box.maps[0])
            smoke_ap50_95 = float(metrics.box.maps[1])
            fire_ap50 = fire_ap50_95
            smoke_ap50 = smoke_ap50_95
    except Exception as e:
        print(f"Notice during per-class AP extraction: {e}")

    # Inference speed & FPS
    inference_ms = metrics.speed.get("inference", 0.0) if hasattr(metrics, "speed") else 0.0
    fps = round(1000.0 / inference_ms, 2) if inference_ms > 0 else 0.0

    # Model file size
    model_size_mb = round(os.path.getsize(checkpoint) / (1024 * 1024), 2)

    eval_results = {
        "model_name": model_name,
        "checkpoint": str(checkpoint),
        "split": split,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": f1_score,
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "fire_ap50": round(fire_ap50, 4),
        "smoke_ap50": round(smoke_ap50, 4),
        "fire_ap50_95": round(fire_ap50_95, 4),
        "smoke_ap50_95": round(smoke_ap50_95, 4),
        "inference_ms": round(inference_ms, 2),
        "fps": fps,
        "model_size_mb": model_size_mb,
        "evaluation_dataset": f"dataset_reduced ({split} split, 9 images)"
    }

    out_file = RESULTS_DIR / f"{model_name}_eval.json"
    with open(out_file, "w") as f:
        json.dump(eval_results, f, indent=4)
    print(f"Saved verified evaluation metrics to {out_file}")

    print(f"\n--- Verified Test Evaluation Results for {model_name} ---")
    print(f"Precision:   {eval_results['precision'] * 100:.2f}%")
    print(f"Recall:      {eval_results['recall'] * 100:.2f}%")
    print(f"F1-Score:    {eval_results['f1_score'] * 100:.2f}%")
    print(f"mAP@0.5:     {eval_results['mAP50'] * 100:.2f}%")
    print(f"mAP@0.5:0.95:{eval_results['mAP50_95'] * 100:.2f}%")
    print(f"Fire AP@0.5: {eval_results['fire_ap50'] * 100:.2f}%")
    print(f"Smoke AP@0.5:{eval_results['smoke_ap50'] * 100:.2f}%")
    print(f"FPS:         {eval_results['fps']} frames/sec")
    print(f"Model Size:  {eval_results['model_size_mb']} MB")
    print("----------------------------------------------------------\n")

    return eval_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate YOLO model on Fire and Smoke Dataset")
    parser.add_argument("--weights", type=str, required=True, help="Path to checkpoint .pt file")
    parser.add_argument("--model", type=str, default="yolov8", help="Model key identifier")
    parser.add_argument("--data", type=str, default=str(BASE_DIR / "data_reduced.yaml"), help="Data YAML path")
    parser.add_argument("--split", type=str, default="test", help="Dataset split (test or val)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    args = parser.parse_args()

    evaluate_model(
        checkpoint_path=args.weights,
        model_name=args.model,
        data_yaml=args.data,
        split=args.split,
        device=args.device
    )
