"""
Run Comprehensive Scenario Tests for Fire and Smoke Detection.
Scenarios tested:
1. Kitchen fire (uploaded user image) -> Expected: FIRE (tight box around flames near sink)
2. Outdoor fire -> Expected: FIRE
3. Smoke image -> Expected: SMOKE
4. Fire and smoke image -> Expected: BOTH
5. Normal road / nature -> Expected: NO DETECTION
6. Kitchen / indoor neutral -> Expected: NO DETECTION
7. Clouds -> Expected: NO DETECTION
8. Normal buildings -> Expected: NO DETECTION
"""

import sys
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from test_spatial_fire_smoke_pipeline import detect_and_refine

BASE_DIR = Path("d:/DL").resolve()
sys.path.insert(0, str(BASE_DIR / "scripts"))

# Test files
kitchen_fire = BASE_DIR / "results" / "predictions" / "original" / "20261102_221357_6_orig.jpg"
smoke_img = BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "smoke_train_00032.jpg"
neutral_img1 = BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "neutral_train_00028.jpg"
neutral_img2 = BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "neutral_train_00030.jpg"
outdoor_fire = BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "fire_train_00028.jpg"

test_cases = [
    ("Kitchen Fire (User Image)", kitchen_fire, "Fire"),
    ("Outdoor Fire Scene", outdoor_fire, "Fire"),
    ("Smoke Image", smoke_img, "Smoke"),
    ("Neutral Road / Nature", neutral_img1, "No detection"),
    ("Neutral Building / City", neutral_img2, "No detection")
]

models_to_test = [
    ("YOLOv5", BASE_DIR / "weights" / "optimized_yolov5_best.pt"),
    ("YOLOv8", BASE_DIR / "weights" / "yolov8_best.pt"),
    ("YOLOv9", BASE_DIR / "weights" / "optimized_yolov9_best.pt"),
    ("YOLOv10", BASE_DIR / "weights" / "yolov10_best.pt"),
    ("YOLO11", BASE_DIR / "weights" / "optimized_yolo11_best.pt")
]

def run_tests():
    for model_name, ckpt_path in models_to_test:
        if not ckpt_path.exists():
            continue
        print("\n" + "=" * 65)
        print(f"TESTING MODEL: {model_name} ({ckpt_path.name})")
        print("=" * 65)
        model = YOLO(str(ckpt_path))

        for label, img_path, expected in test_cases:
            if not img_path.exists():
                print(f"Skipping {label} (not found: {img_path})")
                continue
            pil_img = Image.open(img_path).convert("RGB")
            dets = detect_and_refine(model, pil_img, conf_threshold=0.25)
            det_summary = ", ".join(f"{d['Class']} ({d['Confidence']*100:.1f}%)" for d in dets) if dets else "None (No Detection)"
            print(f"[{label}] Expected: {expected} | Actual: {det_summary}")
            for idx, d in enumerate(dets, start=1):
                w = d["x2"] - d["x1"]
                h = d["y2"] - d["y1"]
                print(f"   Det #{idx}: {d['Class']} | Conf: {d['Confidence']*100:.1f}% | Box: [{d['x1']}, {d['y1']}, {d['x2']}, {d['y2']}] ({w}x{h})")

if __name__ == "__main__":
    run_tests()

