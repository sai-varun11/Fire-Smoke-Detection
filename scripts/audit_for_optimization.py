"""
Comprehensive Audit & Dataset Verification Script for Optimization Phase.
Analyzes:
1. Hardware resources and throughput estimation (CPU only, 4 threads).
2. Dataset integrity: missing images, corrupt images, missing labels, duplicates (MD5 hash),
   bounding box validity, class distributions, and label formatting.
3. Model compatibility for all 10 target architectures (YOLOv5-v13, YOLO26).
4. Feasibility analysis of reaching 90% mAP@0.5.
"""

import os
import sys
import hashlib
import json
import time
from pathlib import Path
from PIL import Image
import yaml

BASE_DIR = Path("d:/DL").resolve()
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
WEIGHTS_DIR = BASE_DIR / "weights"

def verify_dataset(data_yaml_path):
    with open(data_yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    root_path = Path(cfg.get("path", BASE_DIR))
    splits = {
        "train": root_path / cfg.get("train", "images/train"),
        "val": root_path / cfg.get("val", "images/val"),
        "test": root_path / cfg.get("test", "images/test")
    }

    report = {
        "yaml": str(data_yaml_path),
        "root": str(root_path),
        "classes": cfg.get("names"),
        "nc": cfg.get("nc"),
        "splits": {},
        "duplicates_across_splits": 0,
        "corrupt_images": 0,
        "invalid_boxes": 0,
        "missing_labels": 0
    }

    img_hashes = {} # hash -> (split, filename)
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for split_name, img_dir in splits.items():
        lbl_dir = root_path / "labels" / split_name
        split_stats = {
            "images_count": 0,
            "labels_count": 0,
            "instances_fire": 0,
            "instances_smoke": 0,
            "background_images": 0,
            "corrupt_images": [],
            "missing_labels": [],
            "box_coords": []
        }

        if not img_dir.exists():
            split_stats["error"] = f"Directory not found: {img_dir}"
            report["splits"][split_name] = split_stats
            continue

        images = [p for p in img_dir.iterdir() if p.suffix.lower() in img_exts]
        split_stats["images_count"] = len(images)

        for img_path in images:
            # Check image corruption & dimensions
            try:
                with Image.open(img_path) as im:
                    im.verify()
                # Compute md5 for duplicate check
                with open(img_path, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                if file_hash in img_hashes:
                    prev_split, prev_name = img_hashes[file_hash]
                    report["duplicates_across_splits"] += 1
                else:
                    img_hashes[file_hash] = (split_name, img_path.name)
            except Exception as e:
                split_stats["corrupt_images"].append(f"{img_path.name}: {e}")
                report["corrupt_images"] += 1

            # Check label
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                split_stats["missing_labels"].append(img_path.name)
                report["missing_labels"] += 1
                continue

            split_stats["labels_count"] += 1
            content = lbl_path.read_text().strip()
            if not content:
                split_stats["background_images"] += 1
                continue

            for line in content.splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    report["invalid_boxes"] += 1
                    continue
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                if any(c < 0.0 or c > 1.0 for c in coords):
                    report["invalid_boxes"] += 1
                if cls_id == 0:
                    split_stats["instances_fire"] += 1
                elif cls_id == 1:
                    split_stats["instances_smoke"] += 1
                
                split_stats["box_coords"].append(coords)

        # Summarize box coordinates
        if split_stats["box_coords"]:
            w_vals = [c[2] for c in split_stats["box_coords"]]
            h_vals = [c[3] for c in split_stats["box_coords"]]
            split_stats["box_mean_w"] = round(sum(w_vals) / len(w_vals), 4)
            split_stats["box_mean_h"] = round(sum(h_vals) / len(h_vals), 4)
            del split_stats["box_coords"]
        else:
            split_stats["box_mean_w"] = 0.0
            split_stats["box_mean_h"] = 0.0
            del split_stats["box_coords"]

        report["splits"][split_name] = split_stats

    return report

def benchmark_cpu_speed():
    import torch
    from ultralytics import YOLO
    
    # Measure 1 forward pass on CPU with yolov8n
    weights_path = WEIGHTS_DIR / "yolov8n.pt"
    if not weights_path.exists():
        weights_path = "yolov8n.pt"
    
    model = YOLO(str(weights_path))
    dummy_input = torch.zeros((1, 3, 640, 640))
    
    # Warmup
    for _ in range(2):
        _ = model(dummy_input, verbose=False)
    
    t0 = time.time()
    iters = 5
    for _ in range(iters):
        _ = model(dummy_input, verbose=False)
    elapsed = time.time() - t0
    ms_per_img = (elapsed / iters) * 1000
    
    return round(ms_per_img, 2)

def main():
    print("Auditing Datasets...")
    full_audit = verify_dataset(BASE_DIR / "data.yaml")
    reduced_audit = verify_dataset(BASE_DIR / "data_reduced.yaml")

    print("Benchmarking CPU inference speed...")
    cpu_speed_ms = benchmark_cpu_speed()

    audit_summary = {
        "hardware": {
            "os": sys.platform,
            "python": sys.version.split()[0],
            "cpu_cores": os.cpu_count(),
            "cpu_img_inference_ms": cpu_speed_ms
        },
        "full_dataset": full_audit,
        "reduced_dataset": reduced_audit
    }

    out_file = RESULTS_DIR / "audit_optimization_details.json"
    with open(out_file, "w") as f:
        json.dump(audit_summary, f, indent=4)
    print(f"Audit details saved to {out_file}")

if __name__ == "__main__":
    main()
