from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = BASE_DIR / "weights" / "optimized_yolo11_best.pt"
model = YOLO(str(CKPT_PATH))

test_img_path = BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_22.jpg"
active_image = Image.open(test_img_path).convert("RGB")

print("--- Running test with active_image as PIL Image ---")
conf_threshold = 0.40
iou_threshold = 0.45

# Selected threshold
results = model.predict(
    source=active_image,
    conf=conf_threshold,
    iou=iou_threshold,
    imgsz=640,
    device="cpu",
    verbose=False
)
boxes = results[0].boxes
print(f"Detections at conf >= {conf_threshold*100:.1f}%: {len(boxes)}")
for b in boxes:
    cls_id = int(b.cls[0])
    conf_val = float(b.conf[0])
    print(f"  Class: {model.names[cls_id]} | Conf: {conf_val*100:.2f}% | Box: {[round(float(c), 1) for c in b.xyxy[0]]}")

# Low diagnostic threshold 0.05
results_diag = model.predict(
    source=active_image,
    conf=0.05,
    iou=iou_threshold,
    imgsz=640,
    device="cpu",
    verbose=False
)
diag_boxes = results_diag[0].boxes
print(f"Diagnostic Detections at conf >= 5.0%: {len(diag_boxes)}")
for b in diag_boxes:
    cls_id = int(b.cls[0])
    conf_val = float(b.conf[0])
    print(f"  Class: {model.names[cls_id]} | Conf: {conf_val*100:.2f}% | Box: {[round(float(c), 1) for c in b.xyxy[0]]}")
