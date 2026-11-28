"""
Sequential execution orchestrator for training and evaluating all YOLO model families.
Trains models sequentially to avoid resource contention,
resumes valid incomplete runs, avoids duplicate training,
evaluates immediately, and updates the final comparison table after each model.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

BASE_DIR = Path("d:/DL").resolve()
sys.path.append(str(BASE_DIR))

from scripts.train_model import train_model, MODEL_REGISTRY
from scripts.evaluate import evaluate_model
from scripts.compare_models import build_comparison

# Order of model families to process
MODEL_SEQUENCE = [
    "yolov8",
    "yolo11",
    "yolov9",
    "yolov10",
    "yolov5",
    "yolo12",
    "yolo26",
    "yolov6",
    "yolov7",
    "yolov13"
]

def run_all(
    data_yaml=None,
    epochs=50,
    batch=16,
    imgsz=640,
    device="cpu",
    force_retrain=False
):
    if data_yaml is None:
        data_yaml = str(BASE_DIR / "data_reduced.yaml")

    print("\n" + "=" * 70)
    print("  FIRE & SMOKE YOLO BENCHMARK — SEQUENTIAL EXECUTION ORCHESTRATOR")
    print(f"  Total Models: {len(MODEL_SEQUENCE)}")
    print(f"  Epochs:       {epochs}")
    print(f"  Batch Size:   {batch}")
    print(f"  Data Config:  {data_yaml}")
    print(f"  Device:       {device}")
    print("=" * 70 + "\n")

    results_dir = BASE_DIR / "results"
    weights_dir = BASE_DIR / "weights"
    runs_dir = BASE_DIR / "runs" / "detect"
    results_dir.mkdir(parents=True, exist_ok=True)

    for idx, model_key in enumerate(MODEL_SEQUENCE, start=1):
        norm_key = model_key.lower().replace("-", "").replace("_", "")
        info = MODEL_REGISTRY.get(norm_key, {})
        display_name = info.get("display_name", model_key)

        print(f"\n>>> [{idx}/{len(MODEL_SEQUENCE)}] Processing Model: {display_name} ({norm_key}) <<<")

        eval_file = results_dir / f"{norm_key}_eval.json"
        train_file = results_dir / f"{norm_key}_train.json"
        best_pt = weights_dir / f"{norm_key}_best.pt"

        # Check if already trained and evaluated
        if not force_retrain and eval_file.exists() and best_pt.exists():
            print(f"Model {display_name} has already been evaluated ({eval_file}). Skipping to avoid duplicate training.")
            continue

        # Check if unsupported
        if not info.get("supported", False):
            print(f"Model {display_name} is unsupported. Recording failure rationale...")
            train_model(norm_key, data_yaml=data_yaml, epochs=epochs, batch=batch, imgsz=imgsz, device=device)
            # Update comparison table
            build_comparison()
            continue

        # Check if model training is currently running or completed
        # Check runs directory for completed epochs
        run_dir = runs_dir / f"train_{norm_key}"
        last_pt = run_dir / "weights" / "last.pt"
        run_best_pt = run_dir / "weights" / "best.pt"
        results_csv = run_dir / "results.csv"

        already_finished = False
        if results_csv.exists() and run_best_pt.exists():
            with open(results_csv, "r") as f:
                lines = [l.strip() for l in f if l.strip()]
                # If completed epochs >= epochs
                if len(lines) - 1 >= epochs:
                    already_finished = True
                    print(f"Found completed training run ({len(lines)-1} epochs) for {display_name}.")
                    if not best_pt.exists():
                        import shutil
                        shutil.copy2(run_best_pt, best_pt)

        if not already_finished:
            # Train model
            should_resume = last_pt.exists()
            train_res = train_model(
                norm_key,
                data_yaml=data_yaml,
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                device=device,
                resume=should_resume
            )
            if train_res.get("status") == "Failed":
                print(f"Training failed for {display_name}. Continuing with remaining models...")
                build_comparison()
                continue

        # Evaluate model using best weights
        eval_weights = best_pt if best_pt.exists() else run_best_pt
        if eval_weights.exists():
            print(f"Evaluating {display_name} with weights {eval_weights}...")
            try:
                evaluate_model(
                    checkpoint_path=str(eval_weights),
                    model_name=norm_key,
                    data_yaml=data_yaml,
                    split="val",
                    imgsz=imgsz,
                    device=device
                )
            except Exception as e:
                print(f"Evaluation error for {display_name}: {e}")
        else:
            print(f"No checkpoint available to evaluate {display_name}.")

        # Update comparison table after each model
        print("Updating final benchmark comparison table...")
        build_comparison()

    print("\n" + "=" * 70)
    print("  ALL REQUESTED MODELS PROCESSED!")
    print("=" * 70 + "\n")
    build_comparison()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all YOLO models sequentially")
    parser.add_argument("--data", type=str, default=str(BASE_DIR / "data_reduced.yaml"), help="Data YAML")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per model")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    parser.add_argument("--force", action="store_true", help="Force retrain existing models")
    args = parser.parse_args()

    run_all(
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        force_retrain=args.force
    )
