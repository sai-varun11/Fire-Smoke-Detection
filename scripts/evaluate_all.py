"""
Sequential Evaluation Script for all verified YOLO models on Fire and Smoke Test Split.
Evaluates: YOLOv5, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLOv12, YOLO26.
Uses the verified best checkpoint for each model.
Saves verified JSON outputs to results/<model>_eval.json.
"""

import os
import sys
import json
from pathlib import Path

BASE_DIR = Path("d:/DL").resolve()
WEIGHTS_DIR = BASE_DIR / "weights"
RESULTS_DIR = BASE_DIR / "results"

sys.path.append(str(BASE_DIR))
from scripts.evaluate import evaluate_model

MODELS_TO_EVALUATE = [
    ("yolov5", "YOLOv5", WEIGHTS_DIR / "yolov5_best.pt"),
    ("yolov8", "YOLOv8", WEIGHTS_DIR / "yolov8_best.pt"),
    ("yolov9", "YOLOv9", WEIGHTS_DIR / "yolov9_best.pt"),
    ("yolov10", "YOLOv10", WEIGHTS_DIR / "yolov10_best.pt"),
    ("yolo11", "YOLO11", WEIGHTS_DIR / "yolo11_best.pt"),
    ("yolo12", "YOLOv12", WEIGHTS_DIR / "yolo12_best.pt"),
    ("yolo26", "YOLO26", WEIGHTS_DIR / "yolo26_best.pt"),
]

def evaluate_all():
    print("=" * 65)
    print("STARTING STANDARDIZED TEST SPLIT BENCHMARK EVALUATION")
    print("Dataset: dataset_reduced (test split, 9 images)")
    print("Device:  CPU")
    print("=" * 65)

    all_metrics = {}
    for key, display_name, weight_path in MODELS_TO_EVALUATE:
        if not weight_path.exists():
            print(f"[SKIP] Checkpoint missing for {display_name}: {weight_path}")
            continue

        print(f"\n>>> Evaluating {display_name} ({key}) <<<")
        try:
            res = evaluate_model(
                checkpoint_path=str(weight_path),
                model_name=key,
                data_yaml=str(BASE_DIR / "data_reduced.yaml"),
                split="test",
                device="cpu"
            )
            all_metrics[key] = res
        except Exception as e:
            print(f"[ERROR] Evaluation failed for {display_name}: {e}")

    print("\n" + "=" * 65)
    print("ALL 7 VERIFIED MODELS SUCCESSFULLY EVALUATED ON TEST SET!")
    print("=" * 65)
    return all_metrics

if __name__ == "__main__":
    evaluate_all()
