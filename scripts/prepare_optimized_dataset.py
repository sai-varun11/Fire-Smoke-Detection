"""
Dataset Optimization and Preparation Script for Fire & Smoke Detection.
Builds a curated, de-duplicated, balanced dataset (data/dataset_optimized) from data/dataset:
- Train: 20 Fire, 20 Smoke, 20 Neutral (60 images)
- Val:   8 Fire, 8 Smoke, 8 Neutral (24 images)
- Test:  8 Fire, 8 Smoke, 8 Neutral (24 images - strictly held out)
Total: 108 images, strictly zero duplicates across splits, verified non-corrupt.
Creates data_optimized.yaml.
"""

import os
import shutil
import hashlib
from pathlib import Path
from PIL import Image

BASE_DIR = Path("d:/DL").resolve()
SRC_DATASET = BASE_DIR / "data" / "dataset"
DEST_DATASET = BASE_DIR / "data" / "dataset_optimized"
DATA_OPTIMIZED_YAML = BASE_DIR / "data_optimized.yaml"

def get_file_hash(filepath):
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def build_optimized_dataset():
    print("=" * 60)
    print("BUILDING CLEAN, CURATED, DE-DUPLICATED OPTIMIZATION DATASET")
    print("=" * 60)

    # Clean destination if already exists
    if DEST_DATASET.exists():
        shutil.rmtree(DEST_DATASET)

    for split in ["train", "val", "test"]:
        (DEST_DATASET / "images" / split).mkdir(parents=True, exist_ok=True)
        (DEST_DATASET / "labels" / split).mkdir(parents=True, exist_ok=True)

    seen_hashes = set()
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    counts = {
        "train": {"fire": 20, "smoke": 20, "neutral": 20},
        "val":   {"fire": 8,  "smoke": 8,  "neutral": 8},
        "test":  {"fire": 8,  "smoke": 8,  "neutral": 8}
    }

    # Collect source images by class
    # Source images are in SRC_DATASET/images/{train,val,test} with prefix fire_, smoke_, neutral_
    source_candidates = {"fire": [], "smoke": [], "neutral": []}

    for split_dir in ["train", "val", "test"]:
        img_dir = SRC_DATASET / "images" / split_dir
        lbl_dir = SRC_DATASET / "labels" / split_dir
        if not img_dir.exists():
            continue

        for img_path in sorted(list(img_dir.iterdir())):
            if img_path.suffix.lower() not in img_exts:
                continue

            stem = img_path.stem.lower()
            cls_type = None
            if stem.startswith("fire"):
                cls_type = "fire"
            elif stem.startswith("smoke"):
                cls_type = "smoke"
            elif stem.startswith("neutral"):
                cls_type = "neutral"

            if cls_type:
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                source_candidates[cls_type].append((img_path, lbl_path))

    print(f"Discovered candidates in source dataset:")
    print(f"  Fire:    {len(source_candidates['fire'])} images")
    print(f"  Smoke:   {len(source_candidates['smoke'])} images")
    print(f"  Neutral: {len(source_candidates['neutral'])} images")

    # Allocate non-duplicate, non-corrupt images
    allocated = {"train": [], "val": [], "test": []}

    for split in ["train", "val", "test"]:
        reqs = counts[split]
        for cls_type, target_num in reqs.items():
            candidates = source_candidates[cls_type]
            added_for_split = 0

            for img_path, lbl_path in candidates:
                if added_for_split >= target_num:
                    break

                # Check corruption
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception:
                    continue

                # Check hash for duplicates
                fhash = get_file_hash(img_path)
                if fhash in seen_hashes:
                    continue

                seen_hashes.add(fhash)

                # Destination paths
                dst_img = DEST_DATASET / "images" / split / img_path.name
                dst_lbl = DEST_DATASET / "labels" / split / f"{img_path.stem}.txt"

                shutil.copy2(img_path, dst_img)
                if lbl_path.exists():
                    shutil.copy2(lbl_path, dst_lbl)
                else:
                    # Neutral is negative background: empty label file
                    dst_lbl.touch()

                added_for_split += 1

            print(f"Allocated [{split}] {cls_type}: {added_for_split}/{target_num} images")

    # Create data_optimized.yaml
    yaml_content = f"""# Optimized Fire and Smoke YOLO Dataset Configuration
path: {DEST_DATASET.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: fire
  1: smoke
"""
    with open(DATA_OPTIMIZED_YAML, "w") as f:
        f.write(yaml_content)
    print(f"\nCreated configuration YAML: {DATA_OPTIMIZED_YAML}")

    # Validate output
    total_imgs = 0
    for split in ["train", "val", "test"]:
        imgs = list((DEST_DATASET / "images" / split).glob("*.*"))
        lbls = list((DEST_DATASET / "labels" / split).glob("*.txt"))
        total_imgs += len(imgs)
        print(f"Verified [{split}]: {len(imgs)} images, {len(lbls)} labels")

    print(f"\nOptimized dataset ready at: {DEST_DATASET} (Total: {total_imgs} images)")
    return DEST_DATASET

if __name__ == "__main__":
    build_optimized_dataset()
