from ultralytics import YOLO
from PIL import Image
from pathlib import Path

models = {
    'YOLOv5 (Baseline)': 'd:/DL/weights/yolov5_best.pt',
    'YOLOv5 (Optimized)': 'd:/DL/weights/optimized_yolov5_best.pt',
    'YOLOv8': 'd:/DL/weights/yolov8_best.pt',
    'YOLOv9': 'd:/DL/weights/optimized_yolov9_best.pt',
    'YOLOv10': 'd:/DL/weights/yolov10_best.pt',
    'YOLO11': 'd:/DL/weights/optimized_yolo11_best.pt'
}

images = {
    'Kitchen Fire': 'd:/DL/results/predictions/original/20261102_221357_6_orig.jpg',
    'Outdoor Fire': 'd:/DL/data/dataset_optimized/images/test/fire_train_00028.jpg',
    'Smoke': 'd:/DL/data/dataset_optimized/images/test/smoke_train_00032.jpg',
    'Road': 'd:/DL/data/dataset_optimized/images/test/neutral_train_00028.jpg',
    'Building': 'd:/DL/data/dataset_optimized/images/test/neutral_train_00030.jpg'
}

for m_name, m_path in models.items():
    if not Path(m_path).exists():
        continue
    model = YOLO(m_path)
    print("=" * 65)
    print(f"MODEL: {m_name}")
    print("=" * 65)
    for img_name, img_path in images.items():
        if not Path(img_path).exists():
            continue
        im = Image.open(img_path).convert("RGB")
        res = model.predict(im, conf=0.25, verbose=False)[0]
        preds = [f"{model.names[int(b.cls[0])]}({float(b.conf[0])*100:.1f}%)" for b in res.boxes]
        p_str = ", ".join(preds) if preds else "None"
        print(f"  {img_name:15}: {len(res.boxes)} preds -> {p_str}")

