from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"

img_path = BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_93.jpg"
im = Image.open(img_path).convert("RGB")

models = [
    ("YOLO11 Optimized", WEIGHTS_DIR / "optimized_yolo11_best.pt"),
    ("YOLO11 Baseline", WEIGHTS_DIR / "yolo11_best.pt"),
    ("YOLOv8", WEIGHTS_DIR / "yolov8_best.pt"),
    ("YOLO26", WEIGHTS_DIR / "yolo26_best.pt"),
    ("YOLOv9", WEIGHTS_DIR / "yolov9_best.pt"),
    ("YOLOv5", WEIGHTS_DIR / "yolov5_best.pt"),
    ("YOLOv10", WEIGHTS_DIR / "yolov10_best.pt"),
    ("YOLOv12", WEIGHTS_DIR / "yolo12_best.pt")
]

print("=== Prediction on image_93.jpg Across All Models (conf=0.25) ===")
for name, ckpt in models:
    if not ckpt.exists():
        continue
    m = YOLO(str(ckpt))
    res = m.predict(source=im, conf=0.25, verbose=False)[0]
    preds = [(int(b.cls[0]), m.names[int(b.cls[0])], round(float(b.conf[0]), 3)) for b in res.boxes]
    print(f"  {name:18s}: {preds}")
