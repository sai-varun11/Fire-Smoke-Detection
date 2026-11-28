"""
Audit Dataset Quality Script
Verifies:
1. Image file integrity and corruption
2. Duplicate image detection across splits (data leakage check)
3. Annotation and bounding box syntax/range validation
4. Class distribution (Fire, Smoke, Neutral)
5. Split sizes and balance
"""

import os
import hashlib
from pathlib import Path
from PIL import Image

BASE_DIR = Path("d:/DL").resolve()

def get_image_hash(img_path):
    with open(img_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def audit_dataset(ds_path):
    print("=" * 70)
    print(f"AUDITING DATASET: {ds_path}")
    print("=" * 70)
    
    splits = ["train", "val", "test"]
    hashes = {s: {} for s in splits}
    corrupted = []
    box_stats = {s: {"fire": 0, "smoke": 0, "empty": 0, "invalid": 0} for s in splits}
    
    for split in splits:
        img_dir = ds_path / "images" / split
        lbl_dir = ds_path / "labels" / split
        
        if not img_dir.exists():
            print(f"Directory missing: {img_dir}")
            continue
            
        imgs = [f for f in img_dir.glob("*.*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
        print(f"\nSplit '{split}': Found {len(imgs)} images")
        
        for img_file in imgs:
            # Check corruption
            try:
                with Image.open(img_file) as im:
                    im.verify()
            except Exception as e:
                corrupted.append((split, img_file.name, str(e)))
                continue
                
            # Hash
            h = get_image_hash(img_file)
            hashes[split][h] = img_file.name
            
            # Label check
            lbl_file = lbl_dir / f"{img_file.stem}.txt"
            if not lbl_file.exists():
                box_stats[split]["invalid"] += 1
                continue
                
            content = lbl_file.read_text().strip()
            if not content:
                box_stats[split]["empty"] += 1
            else:
                for line in content.splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        box_stats[split]["invalid"] += 1
                        continue
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    # verify coords in [0, 1]
                    if any(c < 0.0 or c > 1.0 for c in coords):
                        box_stats[split]["invalid"] += 1
                    elif cls_id == 0:
                        box_stats[split]["fire"] += 1
                    elif cls_id == 1:
                        box_stats[split]["smoke"] += 1
                    else:
                        box_stats[split]["invalid"] += 1

    print("\n--- Summary Statistics ---")
    print(f"Corrupted Images: {len(corrupted)}")
    for split in splits:
        print(f"Split [{split}]: {box_stats[split]['fire']} Fire boxes, {box_stats[split]['smoke']} Smoke boxes, {box_stats[split]['empty']} Neutral (empty) images, {box_stats[split]['invalid']} invalid annotations")

    # Cross-split duplicate check (DATA LEAKAGE)
    print("\n--- Cross-Split Data Leakage Check ---")
    leak_train_val = set(hashes["train"].keys()) & set(hashes["val"].keys())
    leak_train_test = set(hashes["train"].keys()) & set(hashes["test"].keys())
    leak_val_test = set(hashes["val"].keys()) & set(hashes["test"].keys())
    
    print(f"Train <-> Val duplicates:  {len(leak_train_val)}")
    print(f"Train <-> Test duplicates: {len(leak_train_test)}")
    print(f"Val <-> Test duplicates:   {len(leak_val_test)}")
    
    if len(leak_train_test) == 0 and len(leak_val_test) == 0:
        print("VERIFIED: Zero data leakage into test split!")
    else:
        print("WARNING: Data leakage detected across splits!")

if __name__ == "__main__":
    audit_dataset(BASE_DIR / "data" / "dataset_optimized")

