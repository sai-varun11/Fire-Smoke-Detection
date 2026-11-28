"""
TASK 5: Evaluate model confusion between fire and smoke.
Generates per-class confusion matrix and metrics on:
1. dataset_optimized (test split, 24 images)
2. dataset (legacy test split, 300 images)
"""

import json
from pathlib import Path
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = BASE_DIR / "weights" / "optimized_yolo11_best.pt"

model = YOLO(str(CKPT_PATH))

def evaluate_split(data_yaml, split="test"):
    print("=" * 75)
    print(f"EVALUATING: {data_yaml} (split: {split})")
    print("=" * 75)
    
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=640,
        device="cpu",
        verbose=False
    )
    
    # Extract overall metrics
    map50 = float(metrics.box.map50)
    map95 = float(metrics.box.map)
    mp = float(metrics.box.mp)
    mr = float(metrics.box.mr)
    
    # Class-level metrics
    # class_result: [precision, recall, mAP50, mAP50-95]
    c0_res = metrics.box.class_result(0)
    c1_res = metrics.box.class_result(1)
    
    fire_p = float(c0_res[0])
    fire_r = float(c0_res[1])
    fire_ap50 = float(c0_res[2])
    
    smoke_p = float(c1_res[0])
    smoke_r = float(c1_res[1])
    smoke_ap50 = float(c1_res[2])
    
    print(f"Overall Metrics:")
    print(f"  mAP@0.5:      {map50*100:.2f}%")
    print(f"  mAP@0.5:0.95: {map95*100:.2f}%")
    print(f"  Mean Precision: {mp*100:.2f}%")
    print(f"  Mean Recall:    {mr*100:.2f}%")
    print(f"\nPer-Class Breakdown:")
    print(f"  Class 0 (Fire):")
    print(f"    Precision:  {fire_p*100:.2f}%")
    print(f"    Recall:     {fire_r*100:.2f}%")
    print(f"    AP@0.5:     {fire_ap50*100:.2f}%")
    print(f"  Class 1 (Smoke):")
    print(f"    Precision:  {smoke_p*100:.2f}%")
    print(f"    Recall:     {smoke_r*100:.2f}%")
    print(f"    AP@0.5:     {smoke_ap50*100:.2f}%")
    
    # Confusion matrix from metrics
    if hasattr(metrics, "confusion_matrix") and metrics.confusion_matrix is not None:
        cm = metrics.confusion_matrix.matrix
        print(f"\nUltralytics Confusion Matrix (Rows=True, Cols=Pred):")
        print(f"Matrix shape: {cm.shape}")
        print("Classes: [0: fire, 1: smoke, 2: background]")
        print(cm)
        
        # Raw counts
        tp_fire = cm[0, 0]
        fire_as_smoke = cm[0, 1]
        fire_missed = cm[0, 2] if cm.shape[1] > 2 else 0
        
        smoke_as_fire = cm[1, 0]
        tp_smoke = cm[1, 1]
        smoke_missed = cm[1, 2] if cm.shape[1] > 2 else 0
        
        print("\nInterpretation:")
        print(f"  True Fire -> Predicted Fire (TP):       {tp_fire}")
        print(f"  True Fire -> Misclassified as Smoke:    {fire_as_smoke}")
        print(f"  True Fire -> Missed (FN):               {fire_missed}")
        print(f"  True Smoke -> Predicted Smoke (TP):     {tp_smoke}")
        print(f"  True Smoke -> Misclassified as Fire:    {smoke_as_fire}")
        print(f"  True Smoke -> Missed (FN):              {smoke_missed}")
        
    return {
        "mAP50": map50,
        "fire_p": fire_p,
        "fire_r": fire_r,
        "fire_ap50": fire_ap50,
        "smoke_p": smoke_p,
        "smoke_r": smoke_r,
        "smoke_ap50": smoke_ap50
    }

if __name__ == "__main__":
    evaluate_split(BASE_DIR / "data_optimized.yaml", "test")
