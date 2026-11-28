"""
Diagnose Misclassification Problem:
Task 1: Inspect Checkpoint
Task 2: Verify Training Labels & YAML mapping
Task 3: Debug Raw Predictions across thresholds (0.05, 0.15, 0.25, 0.40)
"""

import sys
import yaml
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = BASE_DIR / "weights" / "optimized_yolo11_best.pt"

print("=" * 80)
print("TASK 1: INSPECT THE CHECKPOINT")
print("=" * 80)
print(f"Full Checkpoint Path: {CKPT_PATH}")
assert CKPT_PATH.exists(), f"Checkpoint {CKPT_PATH} does not exist!"

model = YOLO(str(CKPT_PATH))
print(f"Model Architecture: {type(model.model).__name__}")
print(f"Model Task: {model.task}")
print(f"Actual model.names mapping: {model.names}")
print(f"Number of classes: {len(model.names)}")
print(f"Model Overrides: {model.overrides}")

# Recover training yaml if recorded
train_yaml = model.overrides.get("data")
print(f"Dataset YAML from model overrides: {train_yaml}")

print("\n" + "=" * 80)
print("TASK 2: VERIFY DATASET YAMLS AND ANNOTATION LABELS")
print("=" * 80)

yamls = [
    BASE_DIR / "data_optimized.yaml",
    BASE_DIR / "data.yaml"
]

for ypath in yamls:
    if ypath.exists():
        print(f"\nContents of {ypath.name}:")
        with open(ypath, "r") as f:
            ydata = yaml.safe_load(f)
            print(f"  names: {ydata.get('names')}")
            print(f"  nc:    {ydata.get('nc')}")
            print(f"  train: {ydata.get('train')}")
            print(f"  val:   {ydata.get('val')}")
            print(f"  test:  {ydata.get('test')}")

# Inspect actual annotation files
print("\nInspecting representative label files in data/dataset_optimized/labels/train:")
train_label_dir = BASE_DIR / "data" / "dataset_optimized" / "labels" / "train"
fire_labels = list(train_label_dir.glob("fire_*.txt"))[:5]
smoke_labels = list(train_label_dir.glob("smoke_*.txt"))[:5]
neutral_labels = list(train_label_dir.glob("neutral_*.txt"))[:5]

print("  Sample Fire Labels (first line):")
for fl in fire_labels:
    with open(fl) as f:
        print(f"    {fl.name}: {f.readline().strip()}")

print("  Sample Smoke Labels (first line):")
for sl in smoke_labels:
    with open(sl) as f:
        print(f"    {sl.name}: {f.readline().strip()}")

print("  Sample Neutral Labels (file size):")
for nl in neutral_labels:
    print(f"    {nl.name}: {nl.stat().st_size} bytes (empty background file)")

print("\n" + "=" * 80)
print("TASK 3: SEARCHING FOR THE EXACT USER IMAGE AND PREDICTIONS")
print("=" * 80)

candidate_images = [
    # Recent images uploaded at 21:56
    BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_16.jpg",
    BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_7.jpg",
    BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_15.jpg",
    BASE_DIR / "data" / "dataset" / "images" / "test" / "fire_test_00016.jpg",
    BASE_DIR / "data" / "dataset" / "images" / "test" / "fire_test_00007.jpg",
    BASE_DIR / "data" / "dataset" / "images" / "test" / "fire_test_00015.jpg",
    BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_37.jpg",
]

thresholds = [0.05, 0.15, 0.25, 0.40]

for c_img in candidate_images:
    if not c_img.exists():
        continue
    pil_im = Image.open(c_img).convert("RGB")
    res = model.predict(source=pil_im, conf=0.05, verbose=False)[0]
    boxes = res.boxes
    print(f"\nImage: {c_img}")
    print(f"  Dimensions: {pil_im.size[0]}x{pil_im.size[1]}")
    print(f"  Detections found at conf >= 0.05: {len(boxes)}")
    for b in boxes:
        cid = int(b.cls[0])
        cname = model.names[cid]
        cconf = float(b.conf[0])
        coords = [round(float(x), 1) for x in b.xyxy[0]]
        print(f"    -> Class ID {cid} ({cname}) | Conf: {cconf:.4f} ({cconf*100:.2f}%) | Box: {coords}")
