import sys
from pathlib import Path
BASE_DIR = Path("d:/DL").resolve()
sys.path.insert(0, str(BASE_DIR))

from PIL import Image
from ultralytics import YOLO
import app

print("=" * 80)
print("TESTING ALL SCENARIOS WITH APP REFINED INFERENCE ENGINE (YOLO11)")
print("=" * 80)

model = YOLO(str(BASE_DIR / "weights" / "optimized_yolo11_best.pt"))

test_cases = [
    ("Kitchen Fire (User 6.jpg)", "results/predictions/original/20261102_221357_6_orig.jpg", "Fire"),
    ("Outdoor Fire", "data/dataset_optimized/images/test/fire_train_00028.jpg", "Fire"),
    ("Smoke Image", "data/dataset_optimized/images/test/smoke_train_00032.jpg", "Smoke"),
    ("Normal Road", "data/dataset_optimized/images/test/neutral_train_00028.jpg", "None"),
    ("Kitchen Without Fire", "data/dataset_optimized/images/train/neutral_train_00010.jpg", "None"),
    ("Clouds / Sky", "data/dataset_optimized/images/train/neutral_train_00018.jpg", "None"),
    ("Normal Buildings", "data/dataset_optimized/images/test/neutral_train_00030.jpg", "None"),
]

passed_count = 0
for name, rel_path, expected in test_cases:
    p = BASE_DIR / rel_path
    if not p.exists():
        print(f"Skipping {name}: file not found")
        continue
    im = Image.open(p).convert("RGB")
    dets = app.run_fire_smoke_inference(model, im, conf_threshold=0.25)
    annot_pil, d_list = app.draw_custom_detections(im, dets, model.names)

    has_fire = any(d["Class"] == "Fire" for d in d_list)
    has_smoke = any(d["Class"] == "Smoke" for d in d_list)

    if expected == "Fire":
        ok = has_fire and not has_smoke
    elif expected == "Smoke":
        ok = has_smoke and not has_fire
    elif expected == "None":
        ok = len(d_list) == 0
    else:
        ok = False

    status = "PASS" if ok else "FAIL"
    if ok:
        passed_count += 1

    summary = ", ".join([f"{d['Class']} ({d['Confidence']}) [{d['Coordinates [x1, y1, x2, y2]']}]" for d in d_list]) if d_list else "None (0 detections)"
    print(f"[{status}] {name:<26} | Exp: {expected:<6} | Act: {summary}")

print("\n" + "=" * 80)
print(f"RESULT: {passed_count}/{len(test_cases)} scenarios passed!")
print("=" * 80)

