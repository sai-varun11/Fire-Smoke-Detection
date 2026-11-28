"""
Audit and Checkpoint Verification Script for Fire and Smoke Detection Project.
Safely inspects:
1. Python, PyTorch, CUDA, GPU VRAM, CPU, RAM
2. Dataset counts (full and reduced)
3. Weights verification (loadability, class names, nc, completed epochs, custom vs COCO)
4. Backs up results/ to results/backup_phase1/
"""

import os
import sys
import shutil
import json
from pathlib import Path

BASE_DIR = Path("d:/DL").resolve()
RESULTS_DIR = BASE_DIR / "results"
BACKUP_DIR = BASE_DIR / "results" / "backup_phase1"
WEIGHTS_DIR = BASE_DIR / "weights"
RUNS_DIR = BASE_DIR / "runs" / "detect"
DATA_DIR = BASE_DIR / "data"

def backup_results():
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for item in RESULTS_DIR.iterdir():
        if item.is_file():
            dst = BACKUP_DIR / item.name
            if not dst.exists():
                shutil.copy2(item, dst)
    print(f"[AUDIT] Backed up existing results to {BACKUP_DIR}")

def check_system_env():
    import platform
    import torch
    import psutil

    info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2)
    }
    return info

def count_dataset(yaml_path):
    import yaml
    if not yaml_path.exists():
        return {"error": f"{yaml_path} does not exist"}
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    root_path = Path(cfg.get("path", BASE_DIR))
    train_dir = root_path / cfg.get("train", "")
    val_dir = root_path / cfg.get("val", "")
    test_dir = root_path / cfg.get("test", "")

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    def count_imgs(d):
        if not d.exists():
            return 0
        return sum(1 for p in d.iterdir() if p.suffix.lower() in img_exts)

    return {
        "path": str(root_path),
        "nc": cfg.get("nc"),
        "names": cfg.get("names"),
        "train_imgs": count_imgs(train_dir),
        "val_imgs": count_imgs(val_dir),
        "test_imgs": count_imgs(test_dir),
    }

def verify_checkpoints():
    import torch
    from ultralytics import YOLO

    checkpoints_to_audit = [
        # (Model Name, Key, Checkpoint Path, Expected Architecture)
        ("YOLOv5", "yolov5", WEIGHTS_DIR / "yolov5_best.pt", "Ultralytics YOLOv5u"),
        ("YOLOv5 Pretrained", "yolov5_pre", WEIGHTS_DIR / "yolov5nu.pt", "Ultralytics YOLOv5u Base"),
        ("YOLOv6", "yolov6", WEIGHTS_DIR / "yolov6s.pt", "Meituan YOLOv6"),
        ("YOLOv7", "yolov7", WEIGHTS_DIR / "yolov7.pt", "Official YOLOv7"),
        ("YOLOv8", "yolov8", WEIGHTS_DIR / "yolov8_best.pt", "Ultralytics YOLOv8"),
        ("YOLOv8 Pretrained", "yolov8_pre", WEIGHTS_DIR / "yolov8n.pt", "Ultralytics YOLOv8 Base"),
        ("YOLOv9", "yolov9", WEIGHTS_DIR / "yolov9_best.pt", "Ultralytics YOLOv9"),
        ("YOLOv9 Pretrained", "yolov9_pre", WEIGHTS_DIR / "yolov9t.pt", "Ultralytics YOLOv9 Base"),
        ("YOLOv10", "yolov10", WEIGHTS_DIR / "yolov10_best.pt", "Ultralytics YOLOv10"),
        ("YOLOv10 Pretrained", "yolov10_pre", WEIGHTS_DIR / "yolov10n.pt", "Ultralytics YOLOv10 Base"),
        ("YOLO11", "yolo11", WEIGHTS_DIR / "yolo11_best.pt", "Ultralytics YOLO11"),
        ("YOLO11 Pretrained", "yolo11_pre", WEIGHTS_DIR / "yolo11n.pt", "Ultralytics YOLO11 Base"),
        ("YOLOv12", "yolo12", WEIGHTS_DIR / "yolo12_best.pt", "Ultralytics YOLOv12"),
        ("YOLOv12 Pretrained", "yolo12_pre", WEIGHTS_DIR / "yolo12n.pt", "Ultralytics YOLOv12 Base"),
        ("YOLOv13", "yolov13", WEIGHTS_DIR / "yolov13n.pt", "YOLOv13 Non-existent"),
        ("YOLO26", "yolo26", WEIGHTS_DIR / "yolo26_best.pt", "Ultralytics YOLO26"),
        ("YOLO26 Pretrained", "yolo26_pre", WEIGHTS_DIR / "yolo26n.pt", "Ultralytics YOLO26 Base"),
    ]

    results = []
    for model_name, key, ckpt_path, arch in checkpoints_to_audit:
        audit_entry = {
            "model": model_name,
            "key": key,
            "architecture": arch,
            "path": str(ckpt_path),
            "exists": ckpt_path.exists(),
            "size_mb": 0.0,
            "loadable": False,
            "nc": None,
            "class_names": None,
            "is_custom_fire_smoke": False,
            "is_coco_pretrained": False,
            "completed_epochs": None,
            "error": None
        }

        if not ckpt_path.exists():
            audit_entry["error"] = "File does not exist"
            results.append(audit_entry)
            continue

        audit_entry["size_mb"] = round(os.path.getsize(ckpt_path) / (1024 * 1024), 2)

        # Attempt to load checkpoint safely with torch / ultralytics
        try:
            # First try torch.load
            ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            audit_entry["loadable"] = True
            
            # Check epoch
            if isinstance(ckpt_data, dict):
                audit_entry["completed_epochs"] = ckpt_data.get("epoch", None)
                if audit_entry["completed_epochs"] is not None and audit_entry["completed_epochs"] != -1:
                    # PyTorch 0-indexed vs 1-indexed completed
                    audit_entry["completed_epochs"] = audit_entry["completed_epochs"] + 1

            # Try loading with Ultralytics YOLO to inspect class names
            try:
                y_model = YOLO(str(ckpt_path))
                audit_entry["class_names"] = y_model.names
                audit_entry["nc"] = len(y_model.names) if isinstance(y_model.names, (dict, list)) else None
                
                # Check if custom fire and smoke: nc=2 and names contain fire and smoke
                if audit_entry["nc"] == 2:
                    names_str = str(y_model.names).lower()
                    if "fire" in names_str and "smoke" in names_str:
                        audit_entry["is_custom_fire_smoke"] = True
                elif audit_entry["nc"] == 80:
                    audit_entry["is_coco_pretrained"] = True
            except Exception as ye:
                audit_entry["error"] = f"Ultralytics load notice: {ye}"

        except Exception as e:
            audit_entry["loadable"] = False
            audit_entry["error"] = str(e)

        results.append(audit_entry)

    return results

def main():
    print("=" * 60)
    print("RUNNING COMPREHENSIVE PROJECT AUDIT")
    print("=" * 60)

    backup_results()
    env = check_system_env()
    print("\n--- SYSTEM ENVIRONMENT ---")
    print(json.dumps(env, indent=2))

    full_ds = count_dataset(BASE_DIR / "data.yaml")
    red_ds = count_dataset(BASE_DIR / "data_reduced.yaml")
    print("\n--- DATASETS ---")
    print("Full Dataset (data.yaml):", json.dumps(full_ds, indent=2))
    print("Reduced Dataset (data_reduced.yaml):", json.dumps(red_ds, indent=2))

    checkpoints_audit = verify_checkpoints()
    print("\n--- CHECKPOINTS AUDIT ---")
    print(json.dumps(checkpoints_audit, indent=2))

    # Save complete audit to a JSON file
    audit_data = {
        "system_environment": env,
        "dataset_full": full_ds,
        "dataset_reduced": red_ds,
        "checkpoints": checkpoints_audit
    }
    with open(RESULTS_DIR / "audit_data.json", "w") as f:
        json.dump(audit_data, f, indent=4)
    print(f"\n[AUDIT] Detailed audit data saved to {RESULTS_DIR / 'audit_data.json'}")

if __name__ == "__main__":
    main()
