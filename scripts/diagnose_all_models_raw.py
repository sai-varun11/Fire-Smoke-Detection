import sys
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

models = {
    'YOLOv5 (optimized)': 'weights/optimized_yolov5_best.pt',
    'YOLOv5 (baseline)': 'weights/yolov5_best.pt',
    'YOLOv8': 'weights/yolov8_best.pt',
    'YOLOv9': 'weights/optimized_yolov9_best.pt',
    'YOLOv10': 'weights/yolov10_best.pt',
    'YOLO11': 'weights/optimized_yolo11_best.pt'
}

test_images = {
    'Kitchen Fire (User 6.jpg)': 'results/predictions/original/20261102_221357_6_orig.jpg',
    'Outdoor Fire': 'data/dataset_optimized/images/test/fire_train_00028.jpg',
    'Smoke Image': 'data/dataset_optimized/images/test/smoke_train_00032.jpg',
    'Normal Road': 'data/dataset_optimized/images/test/neutral_train_00028.jpg',
    'Normal Building': 'data/dataset_optimized/images/test/neutral_train_00030.jpg',
    'Kitchen Neutral': 'data/dataset_optimized/images/train/neutral_train_00010.jpg',
    'Clouds / Nature': 'data/dataset_optimized/images/train/neutral_train_00018.jpg'
}

print(f"{'Model':<22} | {'Image':<25} | {'Detections (cls:conf)':<40}")
print("-" * 90)

for mname, mpath in models.items():
    if not Path(mpath).exists():
        continue
    m = YOLO(mpath)
    for iname, ipath in test_images.items():
        if not Path(ipath).exists():
            continue
        res = m.predict(ipath, conf=0.25, verbose=False)[0]
        boxes = res.boxes
        if len(boxes) == 0:
            det_summary = "None (0)"
        else:
            det_summary = ", ".join([f"{m.names[int(b.cls[0])]}:{float(b.conf[0]):.2f}" for b in boxes[:4]])
            if len(boxes) > 4:
                det_summary += f" (+{len(boxes)-4} more)"
        print(f"{mname:<22} | {iname:<25} | {det_summary:<40}")
    print("-" * 90)

