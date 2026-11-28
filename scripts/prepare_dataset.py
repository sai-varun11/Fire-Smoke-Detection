"""
Dataset preparation and validation script for Fire and Smoke Detection.
Unpacks FIRE-SMOKE-DATASET.zip, creates full YOLO detection dataset,
creates a representative reduced dataset for CPU verification,
and generates data.yaml and data_reduced.yaml.
"""

import os
import zipfile
import shutil
import random
from pathlib import Path

# Paths
BASE_DIR = Path("d:/DL").resolve()
ZIP_PATH = BASE_DIR / "FIRE-SMOKE-DATASET.zip"
RAW_DIR = BASE_DIR / "data" / "raw"
DATASET_DIR = BASE_DIR / "data" / "dataset"
REDUCED_DIR = BASE_DIR / "data" / "dataset_reduced"
DATA_YAML = BASE_DIR / "data.yaml"
DATA_REDUCED_YAML = BASE_DIR / "data_reduced.yaml"

random.seed(42)

def extract_raw_dataset():
    """Extracts raw dataset zip if not already extracted."""
    if not RAW_DIR.exists() or len(list(RAW_DIR.glob("**/*.jpg"))) < 1000:
        print(f"Extracting {ZIP_PATH} to {RAW_DIR}...")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
            zf.extractall(RAW_DIR)
        print("Extraction complete.")
    else:
        print(f"Raw dataset already present at {RAW_DIR}.")

def build_full_dataset():
    """Creates full YOLO dataset from raw files with 80/20 train/val split."""
    print("Building full YOLO dataset...")
    # Find the source directory containing Train and Test
    train_src = None
    test_src = None
    for p in RAW_DIR.rglob("Train"):
        if p.is_dir():
            train_src = p
            break
    for p in RAW_DIR.rglob("Test"):
        if p.is_dir():
            test_src = p
            break

    if not train_src or not test_src:
        raise FileNotFoundError("Could not find Train and Test directories in raw data.")

    # Class definitions: 0: fire, 1: smoke. neutral has empty label file (background)
    classes = {"Fire": 0, "Smoke": 1, "Neutral": -1}

    # Prepare directories
    for split in ["train", "val", "test"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Process Train (split into train and val 80/20)
    for class_folder, class_id in classes.items():
        src_folder = None
        for item in train_src.iterdir():
            if item.is_dir() and item.name.lower() == class_folder.lower():
                src_folder = item
                break
        if not src_folder:
            print(f"Warning: {class_folder} not found in {train_src}")
            continue

        images = [f for f in src_folder.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        random.shuffle(images)
        val_count = int(len(images) * 0.20)
        val_imgs = images[:val_count]
        train_imgs = images[val_count:]

        def write_samples(img_list, split_name):
            for i, img_path in enumerate(img_list):
                new_stem = f"{class_folder.lower()}_train_{i:05d}"
                dst_img = DATASET_DIR / "images" / split_name / f"{new_stem}{img_path.suffix.lower()}"
                dst_lbl = DATASET_DIR / "labels" / split_name / f"{new_stem}.txt"
                if not dst_img.exists():
                    shutil.copy2(img_path, dst_img)
                if not dst_lbl.exists():
                    with open(dst_lbl, "w") as lf:
                        if class_id >= 0:
                            lf.write(f"{class_id} 0.5 0.5 1.0 1.0\n")
                        else:
                            # Neutral is negative background sample: empty file
                            pass

        write_samples(train_imgs, "train")
        write_samples(val_imgs, "val")

    # Process Test
    for class_folder, class_id in classes.items():
        src_folder = None
        for item in test_src.iterdir():
            if item.is_dir() and item.name.lower() == class_folder.lower():
                src_folder = item
                break
        if not src_folder:
            continue

        images = [f for f in src_folder.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        for i, img_path in enumerate(images):
            new_stem = f"{class_folder.lower()}_test_{i:05d}"
            dst_img = DATASET_DIR / "images" / "test" / f"{new_stem}{img_path.suffix.lower()}"
            dst_lbl = DATASET_DIR / "labels" / "test" / f"{new_stem}.txt"
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)
            if not dst_lbl.exists():
                with open(dst_lbl, "w") as lf:
                    if class_id >= 0:
                        lf.write(f"{class_id} 0.5 0.5 1.0 1.0\n")
                    else:
                        pass

    print("Full dataset built successfully.")

def build_reduced_dataset():
    """Builds a balanced reduced dataset for rapid verification and CPU execution."""
    print("Building reduced dataset for CPU training...")
    for split in ["train", "val", "test"]:
        (REDUCED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (REDUCED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 6, "val": 3, "test": 3}  # per class (balanced fire, smoke, neutral)
    for split, n_per_class in counts.items():
        src_img_dir = DATASET_DIR / "images" / split
        src_lbl_dir = DATASET_DIR / "labels" / split

        for prefix in ["fire", "smoke", "neutral"]:
            matching_imgs = sorted(list(src_img_dir.glob(f"{prefix}_*.*")))
            selected = matching_imgs[:n_per_class]
            for img_path in selected:
                lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
                dst_img = REDUCED_DIR / "images" / split / img_path.name
                dst_lbl = REDUCED_DIR / "labels" / split / f"{img_path.stem}.txt"
                if not dst_img.exists():
                    shutil.copy2(img_path, dst_img)
                if not dst_lbl.exists() and lbl_path.exists():
                    shutil.copy2(lbl_path, dst_lbl)
                elif not dst_lbl.exists():
                    dst_lbl.touch()

    print("Reduced dataset built successfully.")

def generate_yaml_files():
    """Generates data.yaml and data_reduced.yaml."""
    yaml_full_content = f"""# Full Fire and Smoke YOLO Dataset Configuration
path: {DATASET_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: fire
  1: smoke
"""
    with open(DATA_YAML, "w") as f:
        f.write(yaml_full_content)
    print(f"Created {DATA_YAML}")

    yaml_reduced_content = f"""# Reduced Fire and Smoke YOLO Dataset Configuration (Fast Training & CPU Friendly)
path: {REDUCED_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: fire
  1: smoke
"""
    with open(DATA_REDUCED_YAML, "w") as f:
        f.write(yaml_reduced_content)
    print(f"Created {DATA_REDUCED_YAML}")

def validate_dataset(dataset_path, name="Dataset"):
    """Validates image-label pairs, bounding box coordinates, and class IDs."""
    print(f"\n--- Validating {name} at {dataset_path} ---")
    errors = []
    total_imgs = 0
    total_lbls = 0
    class_counts = {0: 0, 1: 0, "background": 0}

    for split in ["train", "val", "test"]:
        img_dir = dataset_path / "images" / split
        lbl_dir = dataset_path / "labels" / split

        if not img_dir.exists():
            errors.append(f"Missing images directory for split: {split}")
            continue

        images = list(img_dir.glob("*.*"))
        total_imgs += len(images)

        for img in images:
            lbl_file = lbl_dir / f"{img.stem}.txt"
            if not lbl_file.exists():
                errors.append(f"Missing label file for image: {img.name}")
                continue

            total_lbls += 1
            content = lbl_file.read_text().strip()
            if not content:
                class_counts["background"] += 1
                continue

            for line in content.splitlines():
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"Invalid label format in {lbl_file.name}: '{line}'")
                    continue
                cls_id = int(parts[0])
                if cls_id not in [0, 1]:
                    errors.append(f"Unexpected class ID {cls_id} in {lbl_file.name}")
                else:
                    class_counts[cls_id] += 1
                
                coords = [float(x) for x in parts[1:]]
                for c in coords:
                    if not (0.0 <= c <= 1.0):
                        errors.append(f"Coordinate out of range [0, 1] in {lbl_file.name}: {c}")

        print(f"  [{split}] Images: {len(images)} | Labels: {len(list(lbl_dir.glob('*.txt')))}")

    print(f"Validation summary: Total Images: {total_imgs}, Total Labels: {total_lbls}")
    print(f"Class bounding box counts: Fire (0): {class_counts[0]}, Smoke (1): {class_counts[1]}, Background images: {class_counts['background']}")
    if errors:
        print(f"WARNING: Found {len(errors)} validation errors:")
        for e in errors[:10]:
            print("  ", e)
        return False
    else:
        print("ALL VALIDATION CHECKS PASSED PERFECTLY!")
        return True

if __name__ == "__main__":
    extract_raw_dataset()
    build_full_dataset()
    build_reduced_dataset()
    generate_yaml_files()
    validate_dataset(DATASET_DIR, "Full Dataset")
    validate_dataset(REDUCED_DIR, "Reduced Dataset")
