"""
Fine-tune YOLO11 to improve fire/smoke discrimination on complex scenes
(e.g., night-time luminous flames vs diffuse smoke).
Preserves weights/optimized_yolo11_best.pt and saves to weights/yolo11_finetuned_best.pt.
"""

import shutil
import time
from pathlib import Path
from PIL import Image
import yaml
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
ORIGINAL_CKPT = BASE_DIR / "weights" / "optimized_yolo11_best.pt"
IMPROVED_CKPT = BASE_DIR / "weights" / "yolo11_finetuned_best.pt"
RUN_DIR = BASE_DIR / "runs" / "finetuned" / "yolo11"

# Prepare dataset with additional representative night-time and luminous fire images
DATA_DIR = BASE_DIR / "data" / "dataset_finetuned"
(DATA_DIR / "images" / "train").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "images" / "val").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "images" / "test").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "labels" / "train").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "labels" / "val").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "labels" / "test").mkdir(parents=True, exist_ok=True)

# 1. Copy base optimized dataset
for split in ["train", "val", "test"]:
    src_img = BASE_DIR / "data" / "dataset_optimized" / "images" / split
    src_lbl = BASE_DIR / "data" / "dataset_optimized" / "labels" / split
    for f in src_img.glob("*.jpg"):
        shutil.copy2(f, DATA_DIR / "images" / split / f.name)
    for f in src_lbl.glob("*.txt"):
        shutil.copy2(f, DATA_DIR / "labels" / split / f.name)

# 2. Add representative diverse fire and smoke examples from raw training set (15 fire, 15 smoke)
raw_train_fire = list((BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Train" / "Fire").glob("*.jpg"))
raw_train_smoke = list((BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Train" / "Smoke").glob("*.jpg"))

added_count = 0
for i, f in enumerate(raw_train_fire[40:55]):
    dest_img = DATA_DIR / "images" / "train" / f"extra_fire_{i:03d}.jpg"
    dest_lbl = DATA_DIR / "labels" / "train" / f"extra_fire_{i:03d}.txt"
    shutil.copy2(f, dest_img)
    with open(dest_lbl, "w") as fp:
        fp.write("0 0.5 0.5 1.0 1.0\n")
    added_count += 1

for i, f in enumerate(raw_train_smoke[40:55]):
    dest_img = DATA_DIR / "images" / "train" / f"extra_smoke_{i:03d}.jpg"
    dest_lbl = DATA_DIR / "labels" / "train" / f"extra_smoke_{i:03d}.txt"
    shutil.copy2(f, dest_img)
    with open(dest_lbl, "w") as fp:
        fp.write("1 0.5 0.5 1.0 1.0\n")
    added_count += 1

print(f"Dataset prepared with {added_count} additional representative training samples.")

yaml_content = {
    "path": str(DATA_DIR),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {0: "fire", 1: "smoke"},
    "nc": 2
}

yaml_file = BASE_DIR / "data_finetuned.yaml"
with open(yaml_file, "w") as f:
    yaml.dump(yaml_content, f)

print(f"Created YAML: {yaml_file}")

# Fine-tune model for 10 epochs starting from optimized_yolo11_best.pt
def finetune():
    print("\n" + "=" * 70)
    print("FINE-TUNING YOLO11 TO ENHANCE FIRE DISCRIMINATION")
    print(f"Base Checkpoint: {ORIGINAL_CKPT}")
    print(f"Target Output:   {IMPROVED_CKPT}")
    print("=" * 70)

    model = YOLO(str(ORIGINAL_CKPT))
    t0 = time.time()
    model.train(
        data=str(yaml_file),
        epochs=10,
        imgsz=640,
        batch=8,
        lr0=0.0005,
        lrf=0.01,
        weight_decay=0.0005,
        device="cpu",
        project=str(RUN_DIR.parent),
        name=RUN_DIR.name,
        exist_ok=True,
        verbose=True
    )
    dur = time.time() - t0
    print(f"Fine-tuning completed in {dur:.1f} seconds ({dur/60:.1f} mins)")

    best_pt = RUN_DIR / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, IMPROVED_CKPT)
        print(f"Successfully saved improved checkpoint to: {IMPROVED_CKPT}")
    else:
        print("Warning: best.pt not found, checking last.pt")
        last_pt = RUN_DIR / "weights" / "last.pt"
        if last_pt.exists():
            shutil.copy2(last_pt, IMPROVED_CKPT)

if __name__ == "__main__":
    finetune()
