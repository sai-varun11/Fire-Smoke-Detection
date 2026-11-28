"""
Evaluate all available checkpoints on the exact same independent test dataset:
data_optimized.yaml (test split, 24 images: 8 fire, 8 smoke, 8 neutral).
"""

import sys
import json
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_YAML = str(BASE_DIR / "data_optimized.yaml")

MODELS_CONFIG = [
    {
        "name": "YOLO11 (Optimized)",
        "key": "yolo11_optimized",
        "base_model": "YOLO11",
        "architecture": "Ultralytics YOLO11",
        "checkpoint": str(BASE_DIR / "weights" / "optimized_yolo11_best.pt"),
        "training_time": "1h 36m 28s",
        "training_seconds": 5788.89,
        "completed_epochs": 50,
        "is_optimized": True,
    },
    {
        "name": "YOLO11 (Baseline)",
        "key": "yolo11_baseline",
        "base_model": "YOLO11",
        "architecture": "Ultralytics YOLO11",
        "checkpoint": str(BASE_DIR / "weights" / "yolo11_best.pt"),
        "training_time": "21m 26s",
        "training_seconds": 1286.96,
        "completed_epochs": 50,
        "is_optimized": False,
    },
    {
        "name": "YOLOv8",
        "key": "yolov8",
        "base_model": "YOLOv8",
        "architecture": "Ultralytics YOLOv8",
        "checkpoint": str(BASE_DIR / "weights" / "yolov8_best.pt"),
        "training_time": "55m 31s",
        "training_seconds": 3331.42,
        "completed_epochs": 50,
        "is_optimized": False,
    },
    {
        "name": "YOLO26",
        "key": "yolo26",
        "base_model": "YOLO26",
        "architecture": "Ultralytics YOLO26",
        "checkpoint": str(BASE_DIR / "weights" / "yolo26_best.pt"),
        "training_time": "21m 39s",
        "training_seconds": 1299.70,
        "completed_epochs": 50,
        "is_optimized": False,
    },
    {
        "name": "YOLOv9",
        "key": "yolov9",
        "base_model": "YOLOv9",
        "architecture": "Ultralytics YOLOv9",
        "checkpoint": str(BASE_DIR / "weights" / "yolov9_best.pt"),
        "training_time": "25m 16s",
        "training_seconds": 1516.35,
        "completed_epochs": 50,
        "is_optimized": False,
    },
    {
        "name": "YOLOv5",
        "key": "yolov5",
        "base_model": "YOLOv5",
        "architecture": "Ultralytics YOLOv5u",
        "checkpoint": str(BASE_DIR / "weights" / "yolov5_best.pt"),
        "training_time": "14m 1s",
        "training_seconds": 841.31,
        "completed_epochs": 50,
        "is_optimized": False,
    },
    {
        "name": "YOLOv10",
        "key": "yolov10",
        "base_model": "YOLOv10",
        "architecture": "Ultralytics YOLOv10",
        "checkpoint": str(BASE_DIR / "weights" / "yolov10_best.pt"),
        "training_time": "22m 5s",
        "training_seconds": 1325.47,
        "completed_epochs": 50,
        "is_optimized": False,
    },
    {
        "name": "YOLOv12",
        "key": "yolo12",
        "base_model": "YOLOv12",
        "architecture": "Ultralytics YOLOv12",
        "checkpoint": str(BASE_DIR / "weights" / "yolo12_best.pt"),
        "training_time": "41m 6s",
        "training_seconds": 2466.24,
        "completed_epochs": 50,
        "is_optimized": False,
    },
]

def evaluate_models():
    results = []
    print("=" * 80)
    print("FAIR FINAL EVALUATION ON INDEPENDENT TEST SET (data_optimized.yaml)")
    print("=" * 80)
    
    for cfg in MODELS_CONFIG:
        ckpt = Path(cfg["checkpoint"])
        if not ckpt.exists():
            print(f"Skipping {cfg['name']}: checkpoint not found at {ckpt}")
            continue
            
        print(f"\nEvaluating {cfg['name']} ({ckpt.name})...")
        try:
            model = YOLO(str(ckpt))
            metrics = model.val(
                data=DATA_YAML,
                split="test",
                imgsz=640,
                device="cpu",
                verbose=False
            )
            
            p = float(metrics.box.mp)
            r = float(metrics.box.mr)
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            map50 = float(metrics.box.map50)
            map50_95 = float(metrics.box.map)
            
            fire_ap = 0.0
            smoke_ap = 0.0
            if hasattr(metrics.box, "class_result"):
                c0 = metrics.box.class_result(0)
                if len(c0) >= 3:
                    fire_ap = float(c0[2])
                c1 = metrics.box.class_result(1)
                if len(c1) >= 3:
                    smoke_ap = float(c1[2])
            
            inf_ms = float(metrics.speed.get("inference", 0.0))
            fps = round(1000.0 / inf_ms, 2) if inf_ms > 0 else 0.0
            size_mb = round(ckpt.stat().st_size / (1024 * 1024), 2)
            
            target_status = "TARGET ACHIEVED" if map50 >= 0.90 else "BELOW TARGET"
            
            eval_record = {
                "name": cfg["name"],
                "base_model": cfg["base_model"],
                "key": cfg["key"],
                "architecture": cfg["architecture"],
                "checkpoint": str(ckpt),
                "model_size_mb": size_mb,
                "completed_epochs": cfg["completed_epochs"],
                "training_time": cfg["training_time"],
                "training_seconds": cfg["training_seconds"],
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1_score": round(f1, 4),
                "map50": round(map50, 4),
                "map50_95": round(map50_95, 4),
                "fire_ap": round(fire_ap, 4),
                "smoke_ap": round(smoke_ap, 4),
                "inference_ms": round(inf_ms, 2),
                "fps": fps,
                "target_achievement": target_status,
                "is_optimized": cfg["is_optimized"]
            }
            results.append(eval_record)
            print(f"  -> mAP@0.5: {map50*100:.2f}% | P: {p*100:.2f}% | R: {r*100:.2f}% | F1: {f1*100:.2f}% | Status: {target_status}")
            
        except Exception as e:
            print(f"Error evaluating {cfg['name']}: {e}")
            
    out_file = BASE_DIR / "results" / "fair_test_evaluations.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nSaved all fair evaluation records to {out_file}")

if __name__ == "__main__":
    evaluate_models()
