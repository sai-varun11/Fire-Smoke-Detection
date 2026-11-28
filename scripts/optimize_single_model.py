"""
Independent Model Optimization Script for Fire and Smoke Detection.
Trains a single model on data_optimized.yaml with tuned hyperparameters,
evaluates on the held-out test split, and saves checkpoint to weights/optimized_<model>_best.pt.
"""

import sys
import time
import json
import shutil
import argparse
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
WEIGHTS_DIR = BASE_DIR / "weights"
RUNS_DIR = BASE_DIR / "runs" / "optimized_runs"
RESULTS_DIR = BASE_DIR / "results"
DATA_YAML = BASE_DIR / "data_optimized.yaml"

MODEL_CONFIGS = {
    "yolo26": {
        "display_name": "YOLO26",
        "base_weight": "weights/yolo26_best.pt",
        "fallback_weight": "weights/yolo26n.pt",
        "architecture": "Ultralytics YOLO26",
        "lr0": 0.003,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "epochs": 10,
        "batch": 8,
        "mosaic": 0.6,
        "close_mosaic": 3
    },
    "yolov9": {
        "display_name": "YOLOv9",
        "base_weight": "weights/yolov9_best.pt",
        "fallback_weight": "weights/yolov9t.pt",
        "architecture": "Ultralytics YOLOv9",
        "lr0": 0.003,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "epochs": 10,
        "batch": 8,
        "mosaic": 0.6,
        "close_mosaic": 3
    },
    "yolov5": {
        "display_name": "YOLOv5",
        "base_weight": "weights/yolov5_best.pt",
        "fallback_weight": "weights/yolov5nu.pt",
        "architecture": "Ultralytics YOLOv5u",
        "lr0": 0.004,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "epochs": 10,
        "batch": 8,
        "mosaic": 0.6,
        "close_mosaic": 3
    },
    "yolov10": {
        "display_name": "YOLOv10",
        "base_weight": "weights/yolov10_best.pt",
        "fallback_weight": "weights/yolov10n.pt",
        "architecture": "Ultralytics YOLOv10",
        "lr0": 0.002,
        "lrf": 0.01,
        "weight_decay": 0.001,  # Anti-overfitting for dual-assignment head
        "epochs": 10,
        "batch": 8,
        "mosaic": 0.5,
        "close_mosaic": 3
    },
    "yolo12": {
        "display_name": "YOLOv12",
        "base_weight": "weights/yolo12_best.pt",
        "fallback_weight": "weights/yolo12n.pt",
        "architecture": "Ultralytics YOLOv12",
        "lr0": 0.0015,
        "lrf": 0.01,
        "weight_decay": 0.001,  # Stronger regularization for attention layers
        "epochs": 10,
        "batch": 8,
        "mosaic": 0.5,
        "close_mosaic": 3
    },
    "yolov8": {
        "display_name": "YOLOv8",
        "base_weight": "weights/yolov8_best.pt",
        "fallback_weight": "weights/yolov8n.pt",
        "architecture": "Ultralytics YOLOv8",
        "lr0": 0.002,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "epochs": 10,
        "batch": 8,
        "mosaic": 0.5,
        "close_mosaic": 3
    }
}

def optimize_model(model_key, epochs_override=None):
    if model_key not in MODEL_CONFIGS:
        print(f"Unknown model key: {model_key}")
        return None

    cfg = MODEL_CONFIGS[model_key]
    epochs = epochs_override or cfg["epochs"]
    display_name = cfg["display_name"]

    print("=" * 70)
    print(f"OPTIMIZING MODEL: {display_name} ({cfg['architecture']})")
    print(f"Epochs: {epochs} | Batch: {cfg['batch']} | lr0: {cfg['lr0']} | Close Mosaic: {cfg['close_mosaic']}")
    print("=" * 70)

    # Determine base weights
    w_path = BASE_DIR / cfg["base_weight"]
    if not w_path.exists():
        w_path = BASE_DIR / cfg["fallback_weight"]
    if not w_path.exists():
        w_path = Path(cfg["fallback_weight"]).name

    print(f"Loading base checkpoint: {w_path}")
    model = YOLO(str(w_path))

    run_dir = RUNS_DIR / model_key
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_res = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        batch=cfg["batch"],
        imgsz=640,
        cache=True,
        workers=0,
        device="cpu",
        lr0=cfg["lr0"],
        lrf=cfg["lrf"],
        weight_decay=cfg["weight_decay"],
        cos_lr=True,
        mosaic=cfg["mosaic"],
        close_mosaic=cfg["close_mosaic"],
        project=str(RUNS_DIR),
        name=model_key,
        exist_ok=True,
        verbose=False
    )
    training_time = time.time() - t0
    print(f"Training completed in {training_time:.1f}s ({training_time/60:.1f} mins)")

    # Resolve best checkpoint
    trained_best = run_dir / "weights" / "best.pt"
    if not trained_best.exists():
        trained_best = run_dir / "weights" / "last.pt"

    dest_best = WEIGHTS_DIR / f"optimized_{model_key}_best.pt"
    if trained_best.exists():
        shutil.copy2(trained_best, dest_best)
        print(f"Saved optimized checkpoint: {dest_best}")

    # Standalone Evaluation on Held-Out Test Set
    print("\n--- Evaluating Optimized Model on Test Split ---")
    eval_model = YOLO(str(dest_best))
    test_metrics = eval_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        device="cpu",
        verbose=False
    )

    p = float(test_metrics.box.mp)
    r = float(test_metrics.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    map50 = float(test_metrics.box.map50)
    map95 = float(test_metrics.box.map)

    fire_ap = 0.0
    smoke_ap = 0.0
    if hasattr(test_metrics.box, "class_result"):
        c0 = test_metrics.box.class_result(0)
        if len(c0) >= 3:
            fire_ap = float(c0[2])
        c1 = test_metrics.box.class_result(1)
        if len(c1) >= 3:
            smoke_ap = float(c1[2])

    inf_ms = float(test_metrics.speed.get("inference", 0.0))
    fps = round(1000.0 / inf_ms, 2) if inf_ms > 0 else 0.0
    size_mb = round(dest_best.stat().st_size / (1024 * 1024), 2)
    target_status = "TARGET ACHIEVED" if map50 >= 0.90 else "BELOW TARGET"

    eval_record = {
        "name": f"{display_name} (Optimized)",
        "base_model": display_name,
        "key": f"{model_key}_optimized",
        "architecture": cfg["architecture"],
        "checkpoint": str(dest_best),
        "model_size_mb": size_mb,
        "completed_epochs": epochs,
        "training_time": f"{int(training_time//60)}m {int(training_time%60)}s",
        "training_seconds": round(training_time, 2),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1_score": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map95, 4),
        "fire_ap": round(fire_ap, 4),
        "smoke_ap": round(smoke_ap, 4),
        "inference_ms": round(inf_ms, 2),
        "fps": fps,
        "target_achievement": target_status,
        "is_optimized": True
    }

    out_json = RESULTS_DIR / f"eval_optimized_{model_key}.json"
    with open(out_json, "w") as f:
        json.dump(eval_record, f, indent=4)

    print(f"\nFinal Test Results for {display_name}:")
    print(f"  mAP@0.5:      {map50*100:.2f}%")
    print(f"  mAP@0.5:0.95: {map95*100:.2f}%")
    print(f"  Precision:    {p*100:.2f}%")
    print(f"  Recall:       {r*100:.2f}%")
    print(f"  F1-Score:     {f1*100:.2f}%")
    print(f"  Fire AP:      {fire_ap*100:.2f}%")
    print(f"  Smoke AP:     {smoke_ap*100:.2f}%")
    print(f"  Status:       {target_status}")

    return eval_record

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Model key (yolo26, yolov9, yolov5, yolov10, yolo12, yolov8)")
    parser.add_argument("--epochs", type=int, default=None, help="Epochs override")
    args = parser.parse_args()

    optimize_model(args.model, args.epochs)
