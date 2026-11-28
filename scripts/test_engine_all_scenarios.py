import sys
from pathlib import Path
BASE_DIR = Path("d:/DL").resolve()
sys.path.insert(0, str(BASE_DIR))

from PIL import Image
from ultralytics import YOLO
from scripts.refined_fire_smoke_engine import run_fire_smoke_inference

models = {
    "YOLOv5 (Optimized)": "weights/optimized_yolov5_best.pt",
    "YOLOv8": "weights/yolov8_best.pt",
    "YOLOv9": "weights/optimized_yolov9_best.pt",
    "YOLOv10": "weights/yolov10_best.pt",
    "YOLO11": "weights/optimized_yolo11_best.pt"
}

scenarios = [
    ("Kitchen Fire (User 6.jpg)", "results/predictions/original/20261102_221357_6_orig.jpg", "Fire"),
    ("Outdoor Fire", "data/dataset_optimized/images/test/fire_train_00028.jpg", "Fire"),
    ("Smoke Image", "data/dataset_optimized/images/test/smoke_train_00032.jpg", "Smoke"),
    ("Fire and Smoke Co-occurrence", "results/predictions/original/20261102_220934_21_orig.jpg", "Fire"),
    ("Normal Road", "data/dataset_optimized/images/test/neutral_train_00028.jpg", "No detection"),
    ("Kitchen Without Fire", "data/dataset_optimized/images/train/neutral_train_00010.jpg", "No detection"),
    ("Clouds / Sky", "data/dataset_optimized/images/train/neutral_train_00018.jpg", "No detection"),
    ("Normal Buildings", "data/dataset_optimized/images/test/neutral_train_00030.jpg", "No detection")
]

print("=" * 85)
print("COMPREHENSIVE MATRIX TEST OF REFINED FIRE & SMOKE ENGINE")
print("=" * 85)

all_model_results = {}

for mname, mpath in models.items():
    p = BASE_DIR / mpath
    if not p.exists():
        print(f"Skipping {mname} (weights not found: {mpath})")
        continue
    
    print(f"\nEvaluating Model: {mname}")
    print("-" * 85)
    model = YOLO(str(p))
    m_passed = 0
    m_total = len(scenarios)

    for sname, spath, expected in scenarios:
        img_p = BASE_DIR / spath
        if not img_p.exists():
            print(f"  [MISSING FILE] {sname}: {spath}")
            continue
        
        im = Image.open(img_p).convert("RGB")
        dets = run_fire_smoke_inference(model, im, conf_threshold=0.25)

        has_fire = any(d["Class"] == "Fire" for d in dets)
        has_smoke = any(d["Class"] == "Smoke" for d in dets)

        if expected == "Fire":
            passed = has_fire and not has_smoke
        elif expected == "Smoke":
            passed = has_smoke and not has_fire
        elif expected == "No detection":
            passed = len(dets) == 0
        else:
            passed = False

        status = "PASS" if passed else "FAIL"
        if passed:
            m_passed += 1

        det_str = ", ".join([f"{d['Class']} ({d['Confidence']*100:.1f}%) [{d['x1']},{d['y1']},{d['x2']},{d['y2']}]" for d in dets]) if dets else "None (0 detections)"
        print(f"  [{status}] {sname:<30} | Exp: {expected:<12} | Act: {det_str}")

    score = (m_passed / m_total) * 100
    all_model_results[mname] = f"{m_passed}/{m_total} ({score:.0f}%)"
    print(f"Model Summary: {mname} -> {m_passed}/{m_total} Passed ({score:.0f}%)")

print("\n" + "=" * 85)
print("FINAL MATRIX SUMMARY:")
for m, res in all_model_results.items():
    print(f"  {m:<25}: {res}")
print("=" * 85)
